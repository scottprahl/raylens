"""Tests for geometric Ray/Sphere/ThinLens helpers in core modules."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from raylens import plane, ray, surface, thin


def test_geometric_ray_move_and_reflect():
    """ray.Ray should move along direction and reflect about plane normals."""
    r = ray.Ray(xyz=(0.0, 1.0, 0.0), uvw=(0.0, 0.0, 2.0))
    r.move(3.0, draw_zy=False)
    assert np.allclose(r.xyz, np.array([0.0, 1.0, 3.0]))
    assert np.allclose(r.uvw, np.array([0.0, 0.0, 1.0]))

    mirror = plane.Plane(xyz=(0.0, 0.0, 5.0), uvw=(0.0, 0.0, 1.0))
    r.reflect_from_plane(mirror)
    assert np.allclose(r.uvw, np.array([0.0, 0.0, -1.0]))


def test_surface_sphere_distance_and_repr(monkeypatch):
    """surface.Sphere should expose geometric intersection behavior."""
    calls = []
    monkeypatch.setattr(plt, "plot", lambda *args, **kwargs: calls.append((args, kwargs)))

    s = surface.Sphere(xyz=(0.0, 0.0, 5.0), R=2.0)
    assert "center=" in str(s)
    assert repr(s).startswith("Sphere(")

    r = ray.Ray(xyz=(0.0, 0.0, 0.0), uvw=(0.0, 0.0, 1.0))
    assert np.isclose(s.distance(r), 3.0)

    miss = ray.Ray(xyz=(0.0, 5.0, 0.0), uvw=(0.0, 0.0, 1.0))
    assert s.distance(miss) == np.inf

    s.draw_zy(ymax=1.0)
    assert calls  # smoke test for drawing path


def test_thin_thinlens_distance_refract_and_draw(monkeypatch):
    """thin.ThinLens should support two-surface stepping API used in docs."""
    calls = []
    monkeypatch.setattr(plt, "plot", lambda *args, **kwargs: calls.append((args, kwargs)))

    lens = thin.ThinLens(xyz=(0.0, 1.0, 10.0), focal_length=50.0, diameter=20.0, thickness=1.0)
    r = ray.Ray(xyz=(0.0, 2.0, 0.0), uvw=(0.0, 0.0, 1.0))

    assert np.isclose(lens.distance(r, which_surface=1), 10.0)
    r.move(10.0, draw_zy=False)
    out1 = lens.refract(r, which_surface=1)
    out2 = lens.refract(r, which_surface=2)
    assert out1.shape == (3,)
    assert out2.shape == (3,)
    assert np.isclose(np.linalg.norm(out1), 1.0)
    assert np.isclose(np.linalg.norm(out2), 1.0)

    lens.draw_zy()
    assert calls
