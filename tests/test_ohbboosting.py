import numpy as np
import pytest

pytest.importorskip("ROOT")

from ohbboosting import Booster


def test_w_rest_booster_validates_event_width():
    with pytest.raises(ValueError, match="Expected one event with 16 values"):
        Booster(np.empty((0, 16))).w_rest_booster(np.zeros(15))


def test_w_rest_booster_returns_pcres_row_shapes():
    event = np.array([
        20.0, 5.0, 30.0, 50.0,
        5.0, 2.0, 10.0, 12.0,
        -15.0, -3.0, -10.0, 40.0,
        -4.0, -1.0, -5.0, 7.0,
    ])

    positive, negative = Booster(event.reshape(1, -1)).w_rest_booster(event)

    assert positive.shape == (1, 4)
    assert negative.shape == (1, 4)
    assert np.isfinite(positive).all()
    assert np.isfinite(negative).all()


def test_angles_are_returned_in_radians_like_pcres():
    booster = Booster(np.empty((0, 16)))
    booster.w_rest_lp = np.array([[0.0, 1.0, 0.0, 1.0]])
    booster.w_rest_ln = np.array([[0.0, -1.0, 0.0, 1.0]])

    (pos_theta, pos_phi), (neg_theta, neg_phi) = booster.lep_theta_phi_in_w_rest()

    np.testing.assert_allclose(pos_theta, [np.pi / 2.0])
    np.testing.assert_allclose(neg_theta, [np.pi / 2.0])
    np.testing.assert_allclose(pos_phi, [np.pi / 2.0])
    np.testing.assert_allclose(neg_phi, [-np.pi / 2.0])
