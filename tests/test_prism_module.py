"""Tests for geometric prism helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np

from raylens import plane, prism, ray


def _equilateral_prism(*, d=1.0, n=1.33):
    """Build a simple equilateral prism used in tests."""
    base_angle = np.deg2rad(60.0)
    base = plane.Plane([0, 0, 0], [0, -1, 0])
    left = plane.Plane([0, 0, 0], [0, -np.cos(base_angle), np.sin(base_angle)])
    right = plane.Plane([0, 0, d], [0, np.cos(base_angle), np.sin(base_angle)])
    return prism.Prism(base, left, right, n=n)


def test_refract_direction_normal_incidence_is_unchanged():
    """A normally incident ray should continue straight."""
    out = prism.refract_direction([0, 0, 1], [0, 0, -1], 1.0, 1.5)
    assert np.allclose(out, np.array([0.0, 0.0, 1.0]))


def test_prism_nearest_hit_and_distance():
    """nearest_hit and distance should report the first positive face hit."""
    p = _equilateral_prism(d=1.0, n=1.33)
    r = ray.Ray([0, 0.4, -0.5], [0, 0.0, 1.0])

    d, idx = p.nearest_hit(r)
    assert np.isclose(d, 0.7309401076758503, atol=1e-12)
    assert idx == 1
    assert np.isclose(p.distance(r), d)


def test_prism_refract_and_trace_through():
    """trace_through should move the ray through two interfaces."""
    p = _equilateral_prism(d=1.0, n=1.33)
    incidence = np.deg2rad(10.0)
    r = ray.Ray([0, 0.4, -0.5], [0, np.sin(incidence), np.cos(incidence)])

    ok = p.trace_through(r)
    assert ok
    assert np.isclose(np.linalg.norm(r.uvw), 1.0)
    assert r.xyz[2] > 0.0


def test_prism_normal_lookup_requires_on_face_point():
    """unit_normal_at should reject points not on any face."""
    p = _equilateral_prism()
    with np.testing.assert_raises(ValueError):
        p.unit_normal_at([0.0, 5.0, 5.0])
