"""Tests for the exact geometric Plane helper."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

from raylens import exact, plane
from raylens.legacy.raytrace_basics import Ray as LegacyRay


def test_plane_normalization_and_repr():
    """Plane should normalize normal vectors and expose readable repr strings."""
    p = plane.Plane(xyz=(0.0, 0.0, 2.0), uvw=(0.0, 0.0, 5.0))
    assert np.isclose(np.linalg.norm(p.uvw), 1.0)
    assert np.isclose(p.D, -2.0)
    assert "xyz=" in str(p)
    assert repr(p).startswith("Plane([")


def test_plane_distance_supports_legacy_and_exact_rays():
    """distance() should work for both legacy and exact ray objects."""
    p = plane.Plane(xyz=(0.0, 0.0, 5.0), uvw=(0.0, 0.0, 1.0))

    legacy = LegacyRay(xyz=(0.0, 1.0, 1.0), uvw=(0.0, 0.0, 1.0))
    assert np.isclose(p.distance(legacy), 4.0)

    exact_ray = exact.Exact(xyz=(0.0, 1.0, 1.0), uvw=(0.0, 0.0, 1.0))
    assert np.isclose(p.distance(exact_ray), 4.0)

    parallel = LegacyRay(xyz=(0.0, 1.0, 1.0), uvw=(1.0, 0.0, 0.0))
    assert p.distance(parallel) == np.inf


def test_plane_is_in_plane_and_draw_zy(monkeypatch):
    """Point membership and drawing helper should produce expected geometry."""
    calls = []
    monkeypatch.setattr(plt, "plot", lambda *args, **kwargs: calls.append((args, kwargs)))

    p1 = plane.Plane(xyz=(0.0, 0.0, 2.0), uvw=(0.0, 0.0, 1.0))
    assert p1.is_in_plane((1.0, 5.0, 2.0))
    assert not p1.is_in_plane((1.0, 5.0, 2.1))
    p1.draw_zy(ymin=-1.0, ymax=1.0, zmin=0.0, zmax=5.0)
    assert np.allclose(calls[-1][0][0], [2.0, 2.0])
    assert np.allclose(calls[-1][0][1], [-1.0, 1.0])

    p2 = plane.Plane(xyz=(0.0, 3.0, 0.0), uvw=(0.0, 1.0, 0.0))
    p2.draw_zy(ymin=-10.0, ymax=10.0, zmin=0.0, zmax=4.0)
    assert np.allclose(calls[-1][0][0], [0.0, 4.0])
    assert np.allclose(calls[-1][0][1], [3.0, 3.0])
