"""Tests for ray primitives and layout helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import matplotlib.pyplot as plt

from raylens import layout, mirror, ray, surface
from raylens.legacy import raytrace1 as legacy_rt1


def test_paraxial_move_move_to_plane_and_bend():
    """Paraxial ray should propagate and bend with expected first-order updates."""
    r = ray.Paraxial(z=-50.0, y=8.0, u=0.02)
    r.move(30.0, draw=False)
    assert np.isclose(r.z, -20.0)
    assert np.isclose(r.y, 7.4)

    r.move_to_plane(0.0, draw=False)
    assert np.isclose(r.z, 0.0)
    assert np.isclose(r.y, 7.0)

    s = surface.Spherical(n_before=1.0, n_after=1.5, R=100.0, vertex=0.0)
    old_u = r.u
    r.bend(s)
    expected_u = (1 - s.mu) / s.R * r.y + s.mu * old_u
    assert np.isclose(r.u, expected_u)


def test_exact_move_and_move_to_plane():
    """Exact ray move operations should update position using current direction cosines."""
    r = ray.Exact(xyz=(1.0, 2.0, 3.0), uvw=(0.1, 0.2, 0.9))
    r.move(4.0, draw=False)
    L = 2 * 4.0 / 0.9
    assert np.isclose(r.x, 1.0 + L * 0.1)
    assert np.isclose(r.y, 2.0 + L * 0.2)
    assert np.isclose(r.z, 7.0)

    r.move_to_plane(10.0, draw=False)
    assert np.isclose(r.z, 10.0)


def test_exact_move_and_bend_on_axis_normal_incidence():
    """On-axis exact tracing through a spherical interface should stay on axis."""
    s = surface.Spherical(n_before=1.0, n_after=1.5, R=80.0, vertex=5.0)
    r = ray.Exact(xyz=(0.0, 0.0, -30.0), uvw=(0.0, 0.0, 1.0))
    r.move_and_bend(s, t=35.0, draw=False)
    assert np.isclose(r.x, 0.0)
    assert np.isclose(r.y, 0.0)
    assert np.isclose(r.z, 5.0)
    assert np.isclose(r.u, 0.0)
    assert np.isclose(r.v, 0.0)
    assert np.isclose(r.w, 1.0)


def test_layout_arrays_and_yu_raytrace_manual_values():
    """Array helpers and paraxial y-u tracing should follow known update equations."""
    n = np.array([1.0, 1.5, 1.0])
    R = np.array([np.inf, 50.0, -50.0])
    d = np.array([-250.0, 4.0, 60.0])
    assert layout.arrays_of_same_length(n, R, d)
    assert layout.arrays_of_same_length((n, R, d))
    assert not layout.arrays_of_same_length(n, R[:-1], d)

    y, u = layout.yu_raytrace(n, R, d, y_start=0.0, u_start=0.08)
    assert y.shape == (3,)
    assert u.shape == (3,)
    assert np.isclose(y[1], -20.0)
    assert np.isclose(u[1], 0.08)
    assert np.isclose(u[2], 0.18666666666666668)
    assert np.isclose(y[2], -19.253333333333334)


def test_layout_aberrations_and_deprecated_alias():
    """aberrations should return five terms and raytrace alias should warn."""
    n = np.array([1.0, 1.5, 1.0])
    R = np.array([np.inf, 50.0, -50.0])
    d = np.array([-250.0, 4.0, 60.0])
    y_axial, u_axial = layout.yu_raytrace(n, R, d, y_start=0.0, u_start=0.08)
    y_chief, u_chief = layout.yu_raytrace(n, R, d, y_start=20.0, u_start=0.02)

    ab = layout.aberrations(n, R, y_axial, u_axial, y_chief, u_chief, seidel=False)
    assert ab.shape == (5,)
    assert np.all(np.isfinite(ab))

    with pytest.warns(DeprecationWarning):
        y_alias, u_alias = layout.raytrace(n, R, d, y_start=0.0, u_start=0.08)
    y_direct, u_direct = layout.yu_raytrace(n, R, d, y_start=0.0, u_start=0.08)
    assert np.allclose(y_alias, y_direct)
    assert np.allclose(u_alias, u_direct)


def test_legacy_raytrace1_basics(monkeypatch):
    """Legacy raytrace1 objects should remain constructible and operational."""
    monkeypatch.setattr(plt, "show", lambda: None)

    r = legacy_rt1.Ray(xyz=(0.0, 1.0, 0.0), uvw=(0.0, 0.0, 1.0))
    r.move(2.0, draw=False)
    assert np.allclose(r.xyz, np.array([0.0, 1.0, 2.0]))

    s = legacy_rt1.SphericalSurface(vertex=0.0, R=20.0, mu=1.0)
    s.draw()  # smoke test
    legacy_rt1.trace_ray(z_object=-200.0, n=1.5, R1=80.0, R2=-80.0, t=6.0, h=10.0)


def test_layout_mirror_virtual_image_uses_dashed_extensions_only():
    """Virtual mirror images use dashed extensions; solid rays stop at mirror."""
    m = mirror.Spherical(R=500.0)
    lay = layout.Spherical(m)
    lay.draw_object_image(z_object=-200.0, y_object=100.0, rays=True, virtual=True)

    dotted = [line for line in plt.gca().lines if line.get_linestyle() == ":"]
    assert len(dotted) == 2

    for line in dotted:
        x = np.asarray(line.get_xdata(), dtype=float)
        assert np.isclose(x[0], 0.0)
        assert x[-1] > 0.0

    solid_object_rays = [
        line
        for line in plt.gca().lines
        if line.get_linestyle() == "-" and line.get_color() in ("blue", "red") and len(line.get_xdata()) == 2
    ]
    assert len(solid_object_rays) == 2
    for line in solid_object_rays:
        x = np.asarray(line.get_xdata(), dtype=float)
        assert np.isclose(x[-1], 0.0)
