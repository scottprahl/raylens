"""Tests for mirror, two_lenses, and thick_mirror functional modules."""

from __future__ import annotations

import numpy as np
import pytest

from raylens import layout, mirror, thick_mirror, two_lenses


def test_mirror_spherical_properties():
    """Mirror wrapper should map to expected effective surface parameters."""
    m = mirror.Spherical(R=100.0, n_env=1.0, vertex=5.0)
    assert np.isclose(m.n_i, 1.0)
    assert np.isclose(m.n_t, -1.0)
    assert np.isclose(m.mu, -1.0)
    assert np.isclose(m.power(), -0.02)
    assert np.isclose(m.EFL(), -50.0)
    assert "vertex = 5.000" in str(m)


def test_mirror_diameter_auto_and_override():
    """Mirror diameter can be auto-derived or overridden with D."""
    m_auto = mirror.Spherical(R=100.0)
    expected_auto = abs(100.0) * np.sin(np.radians(15.0))
    assert np.isclose(m_auto.semi_diameter(), expected_auto)

    m_fixed = mirror.Spherical(R=100.0, D=40.0)
    assert np.isclose(m_fixed.semi_diameter(), 20.0)

    with pytest.raises(ValueError):
        mirror.Spherical(R=100.0, D=250.0)

    with pytest.raises(ValueError):
        mirror.Spherical(R=100.0, auto_half_angle_deg=95.0)


def test_layout_starting_axial_angle_uses_mirror_diameter():
    """Mirror layout launch angle should use the chosen mirror semi-diameter."""
    m = mirror.Spherical(R=100.0, D=40.0, vertex=0.0)
    lay = layout.Spherical(m)
    u = lay.starting_axial_angle(z_start=-200.0)
    assert np.isclose(u, -20.0 / 200.0)


def test_two_lenses_consistency_identities():
    """Two-lens formulas should satisfy internal consistency relationships."""
    f1, f2, d = 0.1, 0.2, 0.05
    z_object = -0.4

    phi = two_lenses.power(f1, f2, d)
    assert np.isclose(two_lenses.EFL(f1, f2, d), 1 / phi)

    pts = two_lenses.cardinal_points(f1, f2, d)
    assert len(pts) == 6
    assert np.isclose(pts[3] - pts[2], two_lenses.hiatus(f1, f2, d))

    z_image = two_lenses.image_distance(f1, f2, d, z_object)
    z_roundtrip = two_lenses.object_distance(f1, f2, d, z_image)
    assert np.isclose(z_roundtrip, z_object)

    mt = two_lenses.transverse_magnification(f1, f2, d, z_object)
    ma = two_lenses.axial_magnification(f1, f2, d, z_object)
    assert np.isclose(ma, z_image**2 / z_object**2)
    assert np.isfinite(mt)


def test_thick_mirror_consistency_identities():
    """Thick-mirror formulas should satisfy inverse and magnification identities."""
    n_lens, R1, R2, t = 1.5, -0.2, -0.3, 0.01
    z_object = -1.0

    phi = thick_mirror.power(n_lens, R1, R2, t=t, n_env=1.0)
    assert np.isclose(thick_mirror.EFL(n_lens, R1, R2, t=t, n_env=1.0), 1 / phi)
    assert np.isclose(thick_mirror.BFL(n_lens, R1, R2, t=t, n_env=1.0), thick_mirror.FFL(n_lens, R1, R2, t=t, n_env=1.0))
    assert np.isclose(thick_mirror.hiatus(n_lens, R1, R2, t, 1.0), 0.0)

    pts = thick_mirror.cardinal_points(n_lens, R1, R2, t=t, n_env=1.0)
    assert len(pts) == 6
    assert np.isclose(pts[5] - t, thick_mirror.BFL(n_lens, R1, R2, t=t, n_env=1.0))

    z_image = thick_mirror.image_distance(n_lens, R1, R2, z_object, t=t, n_env=1.0)
    z_roundtrip = thick_mirror.object_distance(n_lens, R1, R2, z_image, t=t, n_env=1.0)
    assert np.isclose(z_roundtrip, z_object)

    mt = thick_mirror.transverse_magnification(n_lens, R1, R2, z_object, t=t, n_env=1.0)
    ma = thick_mirror.axial_magnification(n_lens, R1, R2, z_object, t=t, n_env=1.0)
    assert np.isclose(ma, mt**2)
