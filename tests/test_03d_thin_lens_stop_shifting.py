"""Regression checks extracted from docs/03d-thin-lens-stop-shifting.ipynb."""

import numpy as np
import pytest

from raylens.paraxial import thin


def test_oslo_reference_without_stop_shift():
    """Base aberration values should match the notebook's OSLO reference block."""
    lens = thin.Lens(1.6520, 150.0, -300.0)
    z_object = np.inf
    h = 25.0
    H = 50.0

    expected = np.array([-0.6580, 0.592695, -1.3285, -0.80414, 0.0])
    got = lens.aberrations(z_object, h, H)
    assert np.allclose(got, expected, atol=1e-4)

    assert lens.CC3(z_object, h, H) == pytest.approx(3 * 0.592695, abs=2e-5)

    _, s2, s3, s4, s5 = lens.aberrations(z_object, h, H, seidel=True)
    seidel_factor = -2 * lens.u_k_prime(z_object, h)
    assert s2 / seidel_factor == pytest.approx(0.592695, abs=1e-5)
    assert s3 / seidel_factor == pytest.approx(-1.3285, abs=1e-4)
    assert s4 / seidel_factor == pytest.approx(-0.80414, abs=1e-5)
    assert s5 / seidel_factor == pytest.approx(0.0, abs=1e-8)


def test_oslo_reference_with_stop_shift():
    """Shifted-stop aberration values should match the notebook's OSLO block."""
    lens = thin.Lens(1.6520, 150.0, -300.0)
    z_object = np.inf
    h = 25.0
    H = 50.0
    z_stop = 20.0

    expected = np.array([-0.6580, 0.790042, -1.7431, -0.80414, 1.6141])
    got = lens.aberrations_with_stop(z_object, h, H, z_stop)
    assert np.allclose(got, expected, atol=1e-4)

    _, s2, s3, s4, s5 = lens.aberrations_with_stop(z_object, h, H, z_stop, seidel=True)
    seidel_factor = -2 * lens.u_k_prime(z_object, h)
    assert s2 / seidel_factor == pytest.approx(0.790042, abs=1e-5)
    assert s3 / seidel_factor == pytest.approx(-1.7431, abs=1e-4)
    assert s4 / seidel_factor == pytest.approx(-0.80414, abs=1e-5)
    assert s5 / seidel_factor == pytest.approx(1.6141, abs=1e-4)
