# Physics-guided Invertible WW Regressor (ww-flow)

Flow-based reconstruction tools for studying
$H \to WW^\ast \to \ell\nu\ell\nu$ kinematics with conditional invertible neural
networks.

The `main` branch targets truth-level W-boson and neutrino kinematics. It uses
a physics-motivated reversible block to convert between W-boson and neutrino
representations, then models the remaining under-constrained degrees of
freedom with a conditional normalizing flow.

Contact: [Yuan-Yen Peng](mailto:yuan-yen.peng@cern.ch)

## Overview

This repository contains a PyTorch Lightning training pipeline for a
conditional INN based on FrEIA `AllInOneBlock` layers. The workflow is:

1. Load reconstructed and truth objects from an HDF5 ntuple.
2. Build reconstructed event observables and conditioning features.
3. Build truth W-boson and neutrino targets.
4. Fit reconstructed, W-coordinate, and physics-coordinate standardizers on
   the training split only.
5. Train a physics-assisted conditional INN with Huber, joint IMQ MMD, and
   padding losses, plus an optional Higgs-mass loss.
6. Use the notebook for post-training validation.

Runtime options are controlled through [`config.yaml`](config.yaml).

## Repository Layout

| File | Purpose |
|------|---------|
| [`train.py`](train.py) | Main training entry point, logging, checkpointing, and early stopping |
| [`config.yaml`](config.yaml) | Data path, output path, model dimensions, and hyperparameters |
| [`model.py`](model.py) | Physics-assisted FrEIA INN and PyTorch Lightning module |
| [`layers.py`](layers.py) | W-to-neutrino reversible block and attention-based conditional subnet |
| [`losses.py`](losses.py) | Symmetric IMQ MMD and optional Higgs-mass loss functions |
| [`load_data.py`](load_data.py) | HDF5 loading and feature construction |
| [`data_module.py`](data_module.py) | Pre-split train/validation/test datasets and deterministic dataloaders |
| [`physics.py`](physics.py) | Basic kinematic helper functions |
| [`ohbboosting.py`](ohbboosting.py) | ROOT-based boosts for helicity-basis studies |
| [`visualize.ipynb`](visualize.ipynb) | Interactive post-training checks and plots |

## Current Configuration

Default values are defined in [`config.yaml`](config.yaml).

| Parameter | Default | Notes |
|-----------|---------|-------|
| `data_path` | `/root/data/danning_h5/ypeng/mc20_qe_v61_recotruth_merged.h5` | Input HDF5 file |
| `project_name` | `hww_inn_regressor` | Log/checkpoint directory name |
| `ckpt_path` | `/root/work/ww-flow/logs/` | Log root |
| `batch_size` | `1024` | Training batch size |
| `epochs` | `1024` | Maximum training epochs |
| `learning_rate` | `5.0e-5` | AdamW learning rate |
| `padding_noise_scale` | `0.05` | Positive normalized-space floor for padding perturbations |
| `num_blocks` | `16` | Number of FrEIA coupling blocks |
| `obs_dim` | `10` | Observed reco variables predicted as `y` |
| `lack_dim` | `6` | Latent/sampled dimension `z` |
| `num_workers` | `0` | Conservative DataLoader worker count |
| `persistent_workers` | `false` | DataLoader worker persistence |
| `pin_memory` | `true` | DataLoader pinned-memory transfer |
| `prefetch_factor` | `2` | DataLoader prefetch factor when workers are enabled |

The `data` section mirrors the independent `ww-pcres` data selection contract.
With `categories: null`, training uses the original `ggF_train`, `ggF_val`, and
`ggF_test` HDF5 groups. `max_events_per_category` can cap each group for smoke
tests without changing split membership.

Active loss weights:

| Loss | Weight | Meaning |
|------|--------|---------|
| `L_x` | `50.0` | Joint MMD over all eight generated and true W coordinates |
| `L_y` | `10.0` | Huber loss on observed reco variables |
| `L_z` | `10.0` | Joint MMD of detached predicted `y` and `z` against `p(y)p(z)` |
| `L_pad` | `10.0` | Zero loss on all eight padding coordinates |
| `L_pad_noise` | `10.0` | Same-`[y,z]` noisy-padding inverse consistency |
| `L_higgs` | `5.0` | Higgs-mass consistency loss |

## Data Layout

`load_data.load_data(data_path)` returns two arrays:

| Name in code | Shape | Meaning |
|--------------|-------|---------|
| `train_obj` / `llvv` | `(N, 23)` | Reconstructed observables and conditioning features |
| `target_obj` / `ww` | `(N, 16)` | Raw truth W-boson and neutrino target variables |

Rows containing NaN or infinite values are removed within each selected HDF5
category. The original train, validation, and test groups remain separate.
Standardization statistics are fitted only on the training group and reused for
validation and test data. The physics coordinates have their own dedicated
eight-dimensional `StandardScaler`.

### Reconstructed Feature Tensor

The first `obs_dim = 10` columns are the directly predicted observed variables:

| Columns | Variables |
|---------|-----------|
| `0:4` | positive lepton `px`, `py`, `pz`, `E` |
| `4:8` | negative lepton `px`, `py`, `pz`, `E` |
| `8:10` | MET `px`, `py` |

The remaining `c_dim = 13` columns are conditioning variables:

| Columns | Variables |
|---------|-----------|
| `10:18` | leading two jets, each as `px`, `py`, `pz`, `E` |
| `18:23` | angular features: `deta(l1,l2)`, `dphi(ll,met)`, `dphi(l1,met)`, `dphi(l2,met)`, `dphi(l1,l2)` |

### Target Tensor

The raw target tensor has 16 columns:

| Columns | Variables |
|---------|-----------|
| `0:3` | truth `W+` momentum `px`, `py`, `pz` |
| `3:6` | truth `W-` momentum `px`, `py`, `pz` |
| `6:8` | truth `W+` and `W-` masses |
| `8:11` | truth neutrino momentum `px`, `py`, `pz` |
| `11:14` | truth anti-neutrino momentum `px`, `py`, `pz` |
| `14:16` | massless neutrino placeholders |

The model consumes the first eight target variables. The remaining truth
neutrino columns are not flow coordinates; neutrino momenta are derived from W
and reco lepton momenta, and neutrino energies are exactly `|p|`.

### Effective Model Dimensions

With the current defaults:

| Dimension | Value |
|-----------|-------|
| `x_dim` | `8` |
| `inputs_dim` | `23` |
| `y_dim` | `10` |
| `c_dim` | `13` |
| `z_dim` | `6` |
| `internal_dim = y_dim + z_dim` | `16` |
| `input_pad = internal_dim - x_dim` | `8` |

## Model Architecture

The active model in [`model.py`](model.py) combines two pieces:

| Component | Role |
|-----------|------|
| `WtoNeutrinoBlock` | Exact conditional bijection between eight W coordinates and eight physics coordinates |
| FrEIA `GraphINN` | Conditional normalizing flow over the standardized internal representation |

Checkpoints created before the bijective coordinate change are incompatible
with the current model. They must be retrained or explicitly migrated; do not
load them by disabling PyTorch's `weights_only` safety checks.

The conditional flow uses an attention-based `CondNet` in [`layers.py`](layers.py).
It embeds the INN half-state plus condition tokens for the two leading jets and
angular high-level features.

For fixed normalized reco
`y = [lep0(px,py,pz,E), lep1(px,py,pz,E), MET(px,py)]`, the physics layout is:

```text
[delta_nu_px, delta_nu_py, nu0_pz, nu1_pz,
 dmet_px, dmet_py, energy_slack0, energy_slack1]
```

Here `nu_i momentum = W_i momentum - lepton_i momentum`,
`dMET = MET - (nu0_T + nu1_T)`, and
`energy_slack_i = log(E_Wi - |p_Wi|)`. The stable forward expression is
`2 log(m_Wi) - log(E_Wi + |p_Wi|)` and requires finite, strictly positive W
masses. In reverse, `total_nu_T = MET - dMET`, the transverse momentum is split
with `delta_nu_T`, and `gap = exp(energy_slack)` gives
`m_W = sqrt(gap * (2 |p_W| + gap))`. No clipping is used in this bijection.
Neutrino energies used for reconstruction or diagnostics are exactly the norm
of the corresponding three-momentum, so neutrinos are structurally massless.

The requested nominal flow remains `x(8) + pad(8) -> y(10) + z(6)`. Reco `y`
also conditions the physics transformation in both directions. Consequently,
this architecture does not satisfy the paper's strict premise that the full
forward map is a deterministic function of `x` alone, so its asymptotic
deterministic-forward posterior theorem does not apply directly.

## Installation

This project is a research codebase and does not currently ship a locked
environment file. Install the core dependencies in a Python environment with
GPU-compatible PyTorch if training on CUDA.

Required Python packages include:

- `numpy`
- `h5py`
- `torch`
- `pytorch-lightning`
- `scikit-learn`
- `PyYAML`
- `FrEIA`
- `matplotlib`

The boosting utilities in [`ohbboosting.py`](ohbboosting.py) also require
PyROOT, because they use `ROOT.TLorentzVector` and `ROOT.TVector3`.

## Training

1. Edit [`config.yaml`](config.yaml) if the data path, log directory, or
   hyperparameters should change.
2. Run training:

```bash
python train.py
```

To enable Weights & Biases logging:

```bash
python train.py --wandb
```

Important runtime behavior:

- If the configured checkpoint project directory already exists, `train.py`
  raises `FileExistsError`; choose another `project_name` or explicitly
  remove/archive the existing directory.
- The trainer uses GPU automatically when `torch.cuda.is_available()` is true.
- Checkpointing monitors `val_loss` and keeps only the best checkpoint.
- CSV logs are written under `logs/<project_name>/log/`.

## Notes

- The HDF5 loader selects the configured pre-split categories independently.
- Jet conditioning uses the leading two jet slots.
- Jet slots with exactly zero four-vectors are masked in the attention-based
  conditional subnet.
- Generated logs, checkpoints, Python bytecode, and local records are ignored
  by [`.gitignore`](.gitignore).

## References

- INN formulation: [Analyzing Inverse Problems with Invertible Neural Networks](https://arxiv.org/abs/1808.04730)
- MMD loss: [A Kernel Two-Sample Test](https://www.jmlr.org/papers/volume13/gretton12a/gretton12a.pdf)
- Boosted-basis motivation: [Testing Bell inequalities in Higgs boson decays](https://arxiv.org/abs/2106.01377)

## License

This repository is distributed under the terms of the [LICENSE](LICENSE) file.
