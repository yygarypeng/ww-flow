import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from layers import WtoNeutrinoBlock


def _raw_events(dtype=torch.float64):
    ww = torch.tensor([
        [45.0, -12.0, 30.0, -20.0, 18.0, -25.0, 80.0, 55.0],
        [30.0, 22.0, -15.0, -35.0, -16.0, 40.0, 72.0, 48.0],
        [-28.0, 14.0, 45.0, 24.0, -30.0, -12.0, 65.0, 42.0],
        [18.0, -26.0, 12.0, -14.0, 33.0, 28.0, 58.0, 36.0],
    ], dtype=dtype)
    reco = torch.tensor([
        [20.0, -5.0, 12.0, 24.0, -8.0, 7.0, -10.0, 16.0, 25.0, -9.0],
        [14.0, 9.0, -7.0, 18.0, -16.0, -4.0, 20.0, 27.0, -12.0, 19.0],
        [-12.0, 8.0, 18.0, 23.0, 10.0, -15.0, -6.0, 20.0, 7.0, -21.0],
        [9.0, -11.0, 4.0, 15.0, -5.0, 14.0, 11.0, 19.0, 16.0, 13.0],
    ], dtype=dtype)
    return ww, reco


def _block(dtype=torch.float64):
    ww, reco = _raw_events(dtype)
    physics = WtoNeutrinoBlock.raw_physics_coordinates(ww, reco)
    ww_scaler = StandardScaler().fit(ww.numpy())
    reco_scaler = StandardScaler().fit(reco.numpy())
    physics_scaler = StandardScaler().fit(physics.numpy())
    return WtoNeutrinoBlock(
        ww_mean=ww_scaler.mean_,
        ww_scale=ww_scaler.scale_,
        reco_mean=reco_scaler.mean_,
        reco_scale=reco_scaler.scale_,
        physics_mean=physics_scaler.mean_,
        physics_scale=physics_scaler.scale_,
    ).to(dtype), ww, reco, physics


def test_raw_physics_coordinates_follow_delta_and_dmet_layout():
    _, ww, reco, _ = _block()
    physics = WtoNeutrinoBlock.raw_physics_coordinates(ww, reco)
    nu0 = ww[:, :3] - reco[:, :3]
    nu1 = ww[:, 3:6] - reco[:, 4:7]

    torch.testing.assert_close(physics[:, :2], nu0[:, :2] - nu1[:, :2])
    torch.testing.assert_close(physics[:, 2], nu0[:, 2])
    torch.testing.assert_close(physics[:, 3], nu1[:, 2])
    torch.testing.assert_close(physics[:, 4:6], reco[:, 8:10] - nu0[:, :2] - nu1[:, :2])


def test_physics_block_round_trips_all_w_coordinates_and_logdet():
    block, ww, reco, _ = _block()
    ww_norm = (ww - block.ww_mean) / block.ww_scale
    reco_norm = (reco - block.reco_mean) / block.reco_scale

    physics_norm, forward_logdet = block(ww_norm, reco_norm)
    ww_reconstructed, reverse_logdet = block(reco_norm, physics_norm, reverse=True)

    torch.testing.assert_close(ww_reconstructed, ww_norm, rtol=1.0e-10, atol=1.0e-10)
    assert forward_logdet.shape == (ww.shape[0],)
    assert reverse_logdet.shape == (ww.shape[0],)
    torch.testing.assert_close(forward_logdet + reverse_logdet, torch.zeros_like(forward_logdet))


def test_physics_block_reverse_round_trip_preserves_all_physics_coordinates():
    block, _, reco, physics = _block()
    reco_norm = (reco - block.reco_mean) / block.reco_scale
    physics_norm = (physics.roll(1, 0) - block.physics_mean) / block.physics_scale

    ww_norm, _ = block(reco_norm, physics_norm, reverse=True)
    physics_reconstructed, _ = block(ww_norm, reco_norm)

    torch.testing.assert_close(physics_reconstructed, physics_norm, rtol=1.0e-10, atol=1.0e-10)


def test_reverse_reconstruction_is_massless_and_obeys_met_identity():
    block, _, reco, physics = _block()
    reco_norm = (reco - block.reco_mean) / block.reco_scale
    physics_norm = (physics - block.physics_mean) / block.physics_scale
    ww_norm, _ = block(reco_norm, physics_norm, reverse=True)
    ww = ww_norm * block.ww_scale + block.ww_mean

    nu0_p = ww[:, :3] - reco[:, :3]
    nu1_p = ww[:, 3:6] - reco[:, 4:7]
    nu0_e = torch.linalg.vector_norm(nu0_p, dim=1)
    nu1_e = torch.linalg.vector_norm(nu1_p, dim=1)
    torch.testing.assert_close(nu0_e.square() - nu0_p.square().sum(1), torch.zeros_like(nu0_e))
    torch.testing.assert_close(nu1_e.square() - nu1_p.square().sum(1), torch.zeros_like(nu1_e))
    torch.testing.assert_close(reco[:, 8:10], nu0_p[:, :2] + nu1_p[:, :2] + physics[:, 4:6])


def test_physics_block_logdet_has_finite_gradients():
    block, ww, reco, _ = _block()
    ww_norm = ((ww - block.ww_mean) / block.ww_scale).requires_grad_()
    reco_norm = ((reco - block.reco_mean) / block.reco_scale).requires_grad_()

    physics_norm, logdet = block(ww_norm, reco_norm)
    (physics_norm.square().mean() + logdet.mean()).backward()

    assert torch.isfinite(physics_norm).all()
    assert torch.isfinite(logdet).all()
    assert torch.isfinite(ww_norm.grad).all()
    assert torch.isfinite(reco_norm.grad).all()


def test_physics_block_logdet_matches_autograd_jacobian():
    block, ww, reco, _ = _block()
    ww_norm = (ww[:1] - block.ww_mean) / block.ww_scale
    reco_norm = (reco[:1] - block.reco_mean) / block.reco_scale

    def transform(single_ww):
        return block(single_ww.unsqueeze(0), reco_norm)[0].squeeze(0)

    jacobian = torch.autograd.functional.jacobian(transform, ww_norm.squeeze(0))
    _, analytic_logdet = block(ww_norm, reco_norm)

    torch.testing.assert_close(
        torch.linalg.slogdet(jacobian).logabsdet,
        analytic_logdet.squeeze(0),
        rtol=1.0e-10,
        atol=1.0e-10,
    )


def test_physics_block_rejects_nonpositive_w_mass():
    block, ww, reco, _ = _block()
    ww[0, 6] = 0.0
    ww_norm = (ww - block.ww_mean) / block.ww_scale
    reco_norm = (reco - block.reco_mean) / block.reco_scale

    with pytest.raises(ValueError, match="strictly positive and finite"):
        block(ww_norm, reco_norm)
