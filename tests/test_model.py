import numpy as np
import pytest
import torch
from types import SimpleNamespace
from sklearn.preprocessing import StandardScaler

from layers import WtoNeutrinoBlock
import model as model_module
from model import INNLightningModule


def _model_and_batch(batch_size=12):
    torch.manual_seed(11)
    reco = torch.randn(batch_size, 23)
    reco[:, 3] = reco[:, :3].square().sum(1).sqrt() + 1.0
    reco[:, 7] = reco[:, 4:7].square().sum(1).sqrt() + 1.0
    ww = torch.randn(batch_size, 8) * 20.0
    ww[:, 6:8] = torch.rand(batch_size, 2) * 50.0 + 30.0

    ww_scaler = StandardScaler().fit(ww.numpy())
    reco_scaler = StandardScaler().fit(reco.numpy())
    raw_physics = WtoNeutrinoBlock.raw_physics_coordinates(ww, reco)
    physics_scaler = StandardScaler().fit(raw_physics.numpy())
    x = torch.from_numpy(ww_scaler.transform(ww.numpy()).astype(np.float32))
    y = torch.from_numpy(reco_scaler.transform(reco.numpy()).astype(np.float32))
    model = INNLightningModule(
        x_dim=8,
        inputs_dim=23,
        y_dim=10,
        z_dim=6,
        c_dim=13,
        num_blocks=1,
        internal_dim=16,
        ww_scaler=ww_scaler,
        lvlv_scaler=reco_scaler,
        physics_scaler=physics_scaler,
        loss_weights={
            "L_x": 1.0,
            "L_y": 1.0,
            "L_z": 1.0,
            "L_pad": 1.0,
            "L_pad_noise": 1.0,
            "L_higgs": 0.0,
        },
    )
    return model, (x, y)


def test_full_flow_is_deterministic_in_train_mode():
    model, (x, y) = _model_and_batch()
    model.train()
    cond = y[:, 10:]

    assert "physics_scaler" not in model.hparams
    assert model.hparams.padding_noise_scale == 0.05
    assert {"ww_mean", "ww_scale", "reco_mean", "reco_scale", "physics_mean", "physics_scale"} <= {
        name for name, _ in model.inn.phys.named_buffers()
    }

    first = model(x, cond, target=y[:, :10])
    second = model(x, cond, target=y[:, :10])

    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])


def test_hyperparameters_and_state_roundtrip_are_weights_only_safe(tmp_path):
    model, (x, y) = _model_and_batch(batch_size=4)
    model.eval()
    cond = y[:, 10:]
    with torch.no_grad():
        expected = model(x, cond, target=y[:, :10])

    artifact_path = tmp_path / "model.pt"
    torch.save(
        {"hyper_parameters": dict(model.hparams), "state_dict": model.state_dict()},
        artifact_path,
    )
    artifact = torch.load(artifact_path, weights_only=True)

    def contains_standard_scaler(value):
        if isinstance(value, StandardScaler):
            return True
        if isinstance(value, dict):
            return any(contains_standard_scaler(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(contains_standard_scaler(item) for item in value)
        return False

    assert not contains_standard_scaler(artifact["hyper_parameters"])
    restored = INNLightningModule(**artifact["hyper_parameters"])
    restored.load_state_dict(artifact["state_dict"])
    restored.eval()
    with torch.no_grad():
        actual = restored(x, cond, target=y[:, :10])

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def test_lz_blocks_gradient_through_predicted_y():
    y_pred = torch.randn(10, 10, requires_grad=True)
    z_pred = torch.randn(10, 6, requires_grad=True)
    y_true = torch.randn(10, 10)
    z_sample = torch.randn(10, 6)

    loss = INNLightningModule.latent_mmd(y_pred, z_pred, y_true, z_sample)
    loss.backward()

    assert y_pred.grad is None
    assert z_pred.grad is not None
    assert torch.isfinite(z_pred.grad).all()


def test_latent_mmd_uses_detached_y_pred_and_supplied_independent_pair(monkeypatch):
    captured = {}

    def spy_mmd(predicted, independent):
        captured["predicted"] = predicted
        captured["independent"] = independent
        return predicted.sum() * 0.0

    monkeypatch.setattr(model_module, "mmd_loss", spy_mmd)
    y_pred = torch.randn(4, 10, requires_grad=True)
    z_pred = torch.randn(4, 6, requires_grad=True)
    y_true = torch.randn(4, 10)
    z_sample = torch.randn(4, 6)

    INNLightningModule.latent_mmd(y_pred, z_pred, y_true, z_sample)

    torch.testing.assert_close(captured["predicted"], torch.cat((y_pred.detach(), z_pred), dim=1))
    torch.testing.assert_close(captured["independent"], torch.cat((y_true, z_sample), dim=1))


def test_lx_uses_w_mass_coordinates_inside_the_joint_eight_dimensional_mmd():
    torch.manual_seed(3)
    truth = torch.randn(16, 8)
    generated = truth.clone()
    baseline = INNLightningModule.input_mmd(generated, truth)
    generated[:, 7] += torch.linspace(-2.0, 2.0, generated.shape[0])
    shifted = INNLightningModule.input_mmd(generated, truth)

    assert shifted > baseline


def test_noisy_padding_loss_blocks_y_gradient_and_uses_sample_target():
    model, (_, y) = _model_and_batch()
    model.train()
    y_pred = torch.randn(y.shape[0], 10, requires_grad=True)
    z_sample = torch.randn(y.shape[0], 6)

    loss = model.noisy_padding_loss(y_pred, z_sample, y[:, 10:])
    loss.backward()

    assert torch.isfinite(loss)
    assert y_pred.grad is None


def test_noisy_padding_changes_only_padding_with_floor_and_reuses_exact_yz(monkeypatch):
    batch_size = 3
    y_pred = torch.randn(batch_size, 10, requires_grad=True)
    z_sample = torch.randn(batch_size, 6)
    cond = torch.randn(batch_size, 13)
    physical_x = torch.arange(batch_size * 8, dtype=torch.float32).reshape(batch_size, 8)
    captured = {}

    class Harness:
        hparams = SimpleNamespace(x_dim=8, padding_noise_scale=0.05)

        def __call__(self, state, condition, target=None, reverse=False):
            if reverse:
                captured["reverse_input"] = state
                return torch.cat((physical_x, torch.zeros(batch_size, 8)), dim=1)
            captured["forward_input"] = state
            captured["forward_target"] = target
            return y_pred.detach(), z_sample.detach()

    def spy_huber(predicted, target):
        captured["loss_predicted"] = predicted
        captured["loss_target"] = target
        return predicted.sum() * 0.0

    monkeypatch.setattr(model_module.torch, "randn_like", lambda tensor: torch.ones_like(tensor))
    monkeypatch.setattr(model_module.F, "huber_loss", spy_huber)

    INNLightningModule.noisy_padding_loss(Harness(), y_pred, z_sample, cond)

    expected_yz = torch.cat((y_pred.detach(), z_sample.detach()), dim=1)
    torch.testing.assert_close(captured["reverse_input"], expected_yz)
    torch.testing.assert_close(captured["forward_input"][:, :8], physical_x)
    torch.testing.assert_close(captured["forward_input"][:, 8:], torch.full((batch_size, 8), 0.05))
    torch.testing.assert_close(captured["forward_target"], y_pred.detach())
    torch.testing.assert_close(captured["loss_predicted"], expected_yz)
    torch.testing.assert_close(captured["loss_target"], expected_yz)


def test_shared_step_samples_z_with_randn_like_independently_of_y(monkeypatch):
    batch_size = 5
    x = torch.randn(batch_size, 8)
    reco = torch.randn(batch_size, 23)
    sampled = torch.full((batch_size, 6), 0.375)
    captured = {}

    class Harness:
        hparams = SimpleNamespace(y_dim=10, x_dim=8)
        loss_weights = {"L_higgs": 0.0}

        def __call__(self, state, cond, target=None, reverse=False):
            if reverse:
                captured["reverse_input"] = state
                return torch.zeros(batch_size, 16)
            return torch.zeros(batch_size, 10), torch.zeros(batch_size, 6)

        def input_mmd(self, generated, truth):
            return generated.sum() * 0.0

        def latent_mmd(self, y_pred, z_pred, y_true, z_sample):
            captured["latent_sample"] = z_sample
            return z_pred.sum() * 0.0

        def noisy_padding_loss(self, y_pred, z_sample, cond):
            captured["padding_sample"] = z_sample
            return z_sample.sum() * 0.0

    random_inputs = []

    def spy_randn_like(tensor):
        random_inputs.append(tensor)
        return sampled

    monkeypatch.setattr(model_module.torch, "randn_like", spy_randn_like)
    INNLightningModule._shared_step(Harness(), (x, reco))

    assert len(random_inputs) == 1
    assert random_inputs[0].shape == (batch_size, 6)
    torch.testing.assert_close(captured["latent_sample"], sampled)
    torch.testing.assert_close(captured["padding_sample"], sampled)
    torch.testing.assert_close(captured["reverse_input"][:, :10], reco[:, :10])
    torch.testing.assert_close(captured["reverse_input"][:, 10:], sampled)


def test_weighted_loss_includes_each_returned_active_loss_once():
    harness = SimpleNamespace(loss_weights={"first": 2.0, "second": 3.0, "third": 5.0})
    losses = {
        "first": torch.tensor(7.0),
        "second": torch.tensor(11.0),
        "third": torch.tensor(13.0),
    }

    result = INNLightningModule._weighted_loss(harness, losses)

    torch.testing.assert_close(result, torch.tensor(112.0))


def test_padding_noise_scale_must_be_positive():
    model, _ = _model_and_batch()

    with pytest.raises(ValueError, match="padding_noise_scale must be positive"):
        model.__class__(
            **{**dict(model.hparams), "padding_noise_scale": 0.0},
        )


def test_combined_training_step_is_finite_and_backpropagates_once():
    model, batch = _model_and_batch()
    model.train()

    with pytest.warns(UserWarning, match="trainer.*not registered"):
        loss = model.training_step(batch, 0)
    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert torch.isfinite(loss)
    assert any(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
