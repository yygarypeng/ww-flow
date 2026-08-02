import numpy as np
import pytest
import torch

from data_module import WBosonDataModule


def _arrays(rows, offset=0.0):
    x = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3) + offset
    y = np.arange(rows * 2, dtype=np.float32).reshape(rows, 2) + offset
    return x, y


def test_presplit_arrays_are_not_resplit_or_refit():
    x_train, y_train = _arrays(5)
    x_val, y_val = _arrays(3, 100.0)
    x_test, y_test = _arrays(2, 200.0)

    dm = WBosonDataModule(
        x_train,
        y_train,
        X_val=x_val,
        Y_val=y_val,
        X_test=x_test,
        Y_test=y_test,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )
    dm.setup()

    assert len(dm.train_ds) == 5
    assert len(dm.val_ds) == 3
    assert len(dm.test_ds) == 2
    np.testing.assert_allclose(dm.train_ds.X.numpy(), x_train)
    np.testing.assert_allclose(dm.val_ds.X.numpy(), x_val)
    np.testing.assert_allclose(dm.test_ds.X.numpy(), x_test)
    assert not hasattr(dm.train_ds, "scaler_X")


def test_presplit_validation_requires_matching_targets():
    x_train, y_train = _arrays(5)
    x_val, _ = _arrays(3, 100.0)

    with pytest.raises(ValueError, match="X_val and Y_val must be provided together"):
        WBosonDataModule(x_train, y_train, X_val=x_val)


def test_dataloaders_use_deterministic_seeded_shuffle():
    x_train, y_train = _arrays(8)
    x_val, y_val = _arrays(2, 100.0)

    def first_batch():
        dm = WBosonDataModule(
            x_train,
            y_train,
            X_val=x_val,
            Y_val=y_val,
            seed=2330,
            batch_size=4,
            num_workers=0,
            pin_memory=False,
        )
        dm.setup()
        return next(iter(dm.train_dataloader()))[0]

    assert torch.equal(first_batch(), first_batch())
