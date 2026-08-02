import numpy as np
import pytest

import train
import torch
from layers import WtoNeutrinoBlock


def test_main_refuses_to_delete_existing_checkpoint_directory(monkeypatch, tmp_path):
    checkpoint_root = tmp_path / "logs"
    project_dir = checkpoint_root / "existing-project"
    project_dir.mkdir(parents=True)
    marker = project_dir / "keep.txt"
    marker.write_text("do not delete")
    cfg = {
        "parameters": {
            "epochs": 1,
            "learning_rate": 1.0e-3,
            "loss_weights": {},
            "num_blocks": 1,
            "obs_dim": 10,
            "lack_dim": 6,
        },
        "paths": {
            "data_path": "unused.h5",
            "project_name": "existing-project",
            "ckpt_path": str(checkpoint_root),
        },
    }
    monkeypatch.setattr(train, "load_config", lambda: cfg)

    with pytest.raises(FileExistsError, match="choose a new project_name or remove/archive it explicitly"):
        train.main(train=True, wandb=False)

    assert marker.read_text() == "do not delete"


@pytest.mark.parametrize("cuda_available, expected_accelerator", [(False, "cpu"), (True, "gpu")])
def test_create_trainer_uses_exactly_one_device(monkeypatch, cuda_available, expected_accelerator):
    captured = {}

    def fake_trainer(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(train.pl, "Trainer", fake_trainer)

    train.create_trainer(max_epochs=3, callbacks=["callback"], logger=["logger"])

    assert captured["accelerator"] == expected_accelerator
    assert captured["devices"] == 1


def test_build_datamodule_fits_standardizers_on_training_split_only(monkeypatch):
    llvv_train = np.arange(4 * 23, dtype=np.float32).reshape(4, 23)
    ww_train = np.arange(4 * 16, dtype=np.float32).reshape(4, 16)
    llvv_val = llvv_train[:2] + 1_000.0
    ww_val = ww_train[:2] + 2_000.0
    llvv_test = llvv_train[:2] + 3_000.0
    ww_test = ww_train[:2] + 4_000.0
    raw_splits = (llvv_train, ww_train, llvv_val, ww_val, llvv_test, ww_test)
    monkeypatch.setattr(train.data, "load_presplit_data", lambda *_args, **_kwargs: raw_splits)

    cfg = {
        "parameters": {
            "seed": 2330,
            "batch_size": 2,
            "num_workers": 0,
            "persistent_workers": False,
            "pin_memory": False,
            "prefetch_factor": 2,
        },
        "data": {"categories": None},
    }

    dm, ww_scaler, lvlv_scaler, physics_scaler = train.build_datamodule(cfg, "unused.h5")

    np.testing.assert_allclose(ww_scaler.mean_, ww_train.mean(axis=0))
    np.testing.assert_allclose(lvlv_scaler.mean_, llvv_train.mean(axis=0))
    raw_physics = WtoNeutrinoBlock.raw_physics_coordinates(
        torch.from_numpy(ww_train[:, :8]),
        torch.from_numpy(llvv_train[:, :10]),
    ).numpy()
    np.testing.assert_allclose(physics_scaler.mean_, raw_physics.mean(axis=0), rtol=1.0e-6)
    assert ww_scaler.mean_.shape == (16,)
    assert lvlv_scaler.mean_.shape == (23,)
    assert physics_scaler.mean_.shape == (8,)
    assert dm.ww_scaler is ww_scaler
    assert dm.lvlv_scaler is lvlv_scaler
    assert dm.physics_scaler is physics_scaler
    np.testing.assert_allclose(dm.train_ds.X.numpy().mean(axis=0), np.zeros(8), atol=1.0e-6)
    np.testing.assert_allclose(dm.train_ds.Y.numpy().mean(axis=0), np.zeros(23), atol=1.0e-6)
    assert dm.val_ds.X.shape == (2, 8)
    assert dm.val_ds.Y.shape == (2, 23)
    assert float(dm.val_ds.X.abs().mean()) > 10.0
    assert float(dm.test_ds.Y.abs().mean()) > 10.0


def test_build_datamodule_preserves_zero_jet_slots_after_standardization(monkeypatch):
    rows = 4
    llvv_train = np.arange(rows * 23, dtype=np.float32).reshape(rows, 23) + 1.0
    ww_train = np.arange(rows * 16, dtype=np.float32).reshape(rows, 16) + 10.0
    llvv_train[0, 10:14] = 0.0
    llvv_train[1, 14:18] = 0.0
    raw_splits = (
        llvv_train,
        ww_train,
        llvv_train.copy(),
        ww_train.copy(),
        llvv_train.copy(),
        ww_train.copy(),
    )
    monkeypatch.setattr(train.data, "load_presplit_data", lambda *_args, **_kwargs: raw_splits)
    cfg = {
        "parameters": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        "data": {},
    }

    dm, *_ = train.build_datamodule(cfg, "unused.h5")

    assert torch.equal(dm.train_ds.Y[0, 10:14], torch.zeros(4))
    assert torch.equal(dm.train_ds.Y[1, 14:18], torch.zeros(4))
