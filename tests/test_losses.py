import pytest
import torch

from losses import higgs_loss, mmd_loss


def test_mmd_loss_is_symmetric_and_has_finite_gradients():
    torch.manual_seed(7)
    x = torch.randn(12, 8, requires_grad=True)
    y = (torch.randn(12, 8) + 0.5).requires_grad_()

    xy = mmd_loss(x, y)
    yx = mmd_loss(y, x)
    torch.testing.assert_close(xy, yx)
    xy.backward()

    assert torch.isfinite(xy)
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(y.grad).all()


def test_mmd_loss_handles_identical_constant_batches():
    x = torch.zeros(4, 8, requires_grad=True)
    loss = mmd_loss(x, x.clone())
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(x.grad).all()


def test_mmd_loss_matches_controlled_multiscale_imq_formula():
    x = torch.tensor([[0.0], [1.0]])
    y = torch.tensor([[10.0], [11.0]])
    bandwidths = torch.tensor([0.05, 0.5, 1.0, 5.0, 50.0])

    def kernel(left, right):
        squared_distance = torch.cdist(left, right).square()
        return sum(scale.square() / (scale.square() + squared_distance + 1.0e-16) for scale in bandwidths)

    expected = kernel(x, x).mean() + kernel(y, y).mean() - 2.0 * kernel(x, y).mean()

    torch.testing.assert_close(mmd_loss(x, y), expected)


def test_higgs_loss_raises_instead_of_returning_detached_nonfinite_penalty():
    x = torch.zeros(2, 8)
    x[0, 0] = torch.nan

    with pytest.raises(ValueError, match="Higgs loss is not finite"):
        higgs_loss(x, mean=[0.0] * 8, scale=[1.0] * 8)
