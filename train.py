import os
import argparse
import yaml
import numpy as np

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.preprocessing import StandardScaler

from model import INNLightningModule
from layers import WtoNeutrinoBlock

from data_module import WBosonDataModule
import load_data as data


# ====== Load config ======
def load_config(config_path="config.yaml"):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def build_datamodule(cfg, data_path):
	params = cfg["parameters"]
	splits = data.load_presplit_data(data_path, data_cfg=cfg.get("data", {}))
	llvv_train, ww_train, llvv_val, ww_val, llvv_test, ww_test = (
		split.astype(np.float32) for split in splits
	)

	ww_scaler = StandardScaler().fit(ww_train)
	lvlv_scaler = StandardScaler().fit(llvv_train)
	raw_physics_train = WtoNeutrinoBlock.raw_physics_coordinates(
		torch.from_numpy(ww_train[:, :8]),
		torch.from_numpy(llvv_train[:, :10]),
	).numpy()
	physics_scaler = StandardScaler().fit(raw_physics_train)

	def transform(llvv, ww):
		X = ww_scaler.transform(ww).astype(np.float32)[..., :8]
		Y = lvlv_scaler.transform(llvv).astype(np.float32)
		for start in (10, 14):
			zero_jet = np.all(llvv[:, start:start + 4] == 0.0, axis=1)
			Y[zero_jet, start:start + 4] = 0.0
		return X, Y

	X_train, Y_train = transform(llvv_train, ww_train)
	X_val, Y_val = transform(llvv_val, ww_val)
	X_test, Y_test = transform(llvv_test, ww_test)
	dm = WBosonDataModule(
		X_train,
		Y_train,
		X_val=X_val,
		Y_val=Y_val,
		X_test=X_test,
		Y_test=Y_test,
		seed=params.get("seed", 114),
		batch_size=params["batch_size"],
		num_workers=params.get("num_workers", 0),
		persistent_workers=params.get("persistent_workers", False),
		pin_memory=params.get("pin_memory", torch.cuda.is_available()),
		prefetch_factor=params.get("prefetch_factor", 2),
	)
	dm.ww_scaler = ww_scaler
	dm.lvlv_scaler = lvlv_scaler
	dm.physics_scaler = physics_scaler
	dm.setup()
	return dm, ww_scaler, lvlv_scaler, physics_scaler


def create_trainer(max_epochs, callbacks, logger):
	return pl.Trainer(
		max_epochs=max_epochs,
		accelerator="gpu" if torch.cuda.is_available() else "cpu",
		devices=1,
		callbacks=callbacks,
		logger=logger,
		log_every_n_steps=500,
		enable_progress_bar=True,
	)

# ===== Main ======
def main(train=True, wandb=False):
	# ---------- load config ----------
	_cfg = load_config()
	_param = _cfg["parameters"]
	EPOCHS = _param["epochs"]
	LEARNING_RATE = _param["learning_rate"]
	LOSS_WEIGHTS = _param["loss_weights"]
	NUM_BLOCKS = _param["num_blocks"]
	OBS_DIM = _param["obs_dim"]
	LACK_DIM = _param["lack_dim"]
	data_path = _cfg["paths"]["data_path"]
	project_name = _cfg["paths"]["project_name"]
	ckpt_path = os.path.join(_cfg["paths"]["ckpt_path"], project_name)

	if train is True:
		if os.path.exists(ckpt_path):
			raise FileExistsError(
				f"Checkpoint project directory already exists: {ckpt_path}; "
				"choose a new project_name or remove/archive it explicitly."
			)
		else:
			print("No existing checkpoint found, starting fresh...")
	else:
		print("Evaluation mode, loading checkpoints...")

	torch.set_default_dtype(torch.float32)
	torch.set_float32_matmul_precision("medium") # "high" is more accurate but slower
	pl.seed_everything(_param.get("seed", 114), workers=True)
	dm, ww_scaler, lvlv_scaler, physics_scaler = build_datamodule(_cfg, data_path)
	ww_dim = dm.X.shape[1] # (N, 8) NO NEUTRINOS
	#  only access lep+-; others are used as cond variables
	inputs_dim = dm.Y.shape[1]
	y_dim = OBS_DIM # dimension of y (observed variables)
	c_dim =inputs_dim - y_dim  # conditioning dimension
	lack_dim = LACK_DIM # number of lacking constraints
	assert lack_dim % 2 == 0, "lack_dim must be even"

	if train is True:
		print("Starting training...")
		print(f"x_dim: {ww_dim}, inputs_dim: {inputs_dim}, y_dim: {y_dim}, z_dim: {lack_dim}, c_dim: {c_dim}")
		print(f"internal_dim: {y_dim + lack_dim}")
		print(f"Expected subnet in_dim during forward pass: {(y_dim + lack_dim) // 2} + {c_dim} = {(y_dim + lack_dim) // 2 + c_dim}")
		model = INNLightningModule(
			x_dim=ww_dim, inputs_dim=inputs_dim,
			internal_dim=y_dim + lack_dim,
			y_dim=y_dim, z_dim=lack_dim, c_dim=c_dim,
			ww_scaler=ww_scaler, lvlv_scaler=lvlv_scaler, physics_scaler=physics_scaler,
			num_blocks=NUM_BLOCKS, lr=LEARNING_RATE,
			loss_weights=LOSS_WEIGHTS,
			padding_noise_scale=_param.get("padding_noise_scale", 0.05),
		)

		ckpt = ModelCheckpoint(
			monitor="val_loss", 
			mode="min", 
			save_top_k=1, # only save the best model
			filename="reg-{epoch:02d}-{val_loss:.2f}"
		)

		early_stopping = EarlyStopping(
			monitor="val_loss",
			patience=128,
			mode="min",
			verbose=False
		)

		csv_logger = CSVLogger(
			save_dir=ckpt_path,
			name="log",
		)

		if wandb:
			wandb_logger = WandbLogger(
				project=project_name,
				name="log",
				save_dir=ckpt_path,
				log_model=True,
			)

			wandb_logger.watch(model, log="all", log_freq=500, log_graph=False)

		trainer = create_trainer(
			max_epochs=EPOCHS,
			callbacks=[ckpt, early_stopping],
			logger=[csv_logger, wandb_logger] if wandb else [csv_logger],
		)

		trainer.fit(model, datamodule=dm)
		if wandb:
			wandb_logger.experiment.finish()
	else:
		print("Loading model from checkpoint for evaluation... return datamodule")
		return dm # use the same random sample for splitting data in datamodule

if __name__ == "__main__":
    from time import time
    
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--wandb', '-w', action='store_true', help='Enable wandb logging')
    args = argparser.parse_args()
    
    start = time()
    main(wandb=args.wandb)
    end = time()
    print(f"Total time: {end - start:.2f} seconds")
    print("Done!")
