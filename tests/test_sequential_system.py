"""Tests for shared sequential paraxial/exact tracing pathways."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from raylens import exact, paraxial, ray, surface
from raylens.sequential import SequentialSystem, trace_exact, trace_paraxial


def _sample_surfaces():
    """Return a simple two-surface refracting system."""
    s1 = surface.Spherical(n_before=1.0, n_after=1.5, R=80.0, vertex=0.0)
    s2 = surface.Spherical(n_before=1.5, n_after=1.0, R=-80.0, vertex=6.0)
    return (s1, s2)


def test_trace_paraxial_matches_manual_step_pipeline():
    """SequentialSystem.trace_paraxial should match manual move_and_bend steps."""
    z_object = -120.0
    h_ray = 10.0
    z_plane = 70.0
    surfaces = _sample_surfaces()

    traced = SequentialSystem(surfaces).trace_paraxial(z_object, h_ray, z_plane=z_plane, draw=False)

    manual = ray.Paraxial(z_object, h_ray, -h_ray / z_object)
    previous_z = z_object
    for current_surface in surfaces:
        manual.move_and_bend(current_surface, current_surface.vertex - previous_z, draw=False)
        previous_z = current_surface.vertex
    manual.move_to_plane(z_plane, draw=False)

    assert np.isclose(traced.z, manual.z)
    assert np.isclose(traced.y, manual.y)
    assert np.isclose(traced.u, manual.u)


def test_trace_exact_matches_manual_step_pipeline():
    """SequentialSystem.trace_exact should match manual move_and_bend steps."""
    z_object = -120.0
    h_ray = 10.0
    z_plane = 70.0
    surfaces = _sample_surfaces()

    traced = SequentialSystem(surfaces).trace_exact(z_object, h_ray, z_plane=z_plane, draw=False)

    theta = np.arctan(h_ray / (2 * z_object))
    manual = ray.Exact(xyz=(0.0, h_ray, z_object), uvw=(0.0, np.sin(theta), np.cos(theta)))
    previous_z = z_object
    for current_surface in surfaces:
        manual.move_and_bend(current_surface, current_surface.vertex - previous_z, draw=False)
        previous_z = current_surface.vertex
    manual.move_to_plane(z_plane, draw=False)

    assert np.isclose(traced.x, manual.x)
    assert np.isclose(traced.y, manual.y)
    assert np.isclose(traced.z, manual.z)
    assert np.isclose(traced.u, manual.u)
    assert np.isclose(traced.v, manual.v)
    assert np.isclose(traced.w, manual.w)


def test_trace_pair_functions_match_class_methods():
    """Top-level trace_paraxial/trace_exact helpers should mirror class methods."""
    z_object = -200.0
    h_ray = 14.0
    z_plane = 90.0
    surfaces = _sample_surfaces()
    system = SequentialSystem(surfaces)

    paraxial_class = system.trace_paraxial(z_object, h_ray, z_plane=z_plane, draw=False)
    paraxial_fn = trace_paraxial(z_object, h_ray, surfaces, z_plane=z_plane, draw=False)
    assert np.isclose(paraxial_class.z, paraxial_fn.z)
    assert np.isclose(paraxial_class.y, paraxial_fn.y)
    assert np.isclose(paraxial_class.u, paraxial_fn.u)

    exact_class = system.trace_exact(z_object, h_ray, z_plane=z_plane, draw=False)
    exact_fn = trace_exact(z_object, h_ray, surfaces, z_plane=z_plane, draw=False)
    assert np.isclose(exact_class.x, exact_fn.x)
    assert np.isclose(exact_class.y, exact_fn.y)
    assert np.isclose(exact_class.z, exact_fn.z)
    assert np.isclose(exact_class.u, exact_fn.u)
    assert np.isclose(exact_class.v, exact_fn.v)
    assert np.isclose(exact_class.w, exact_fn.w)


def test_trace_requires_z_plane_for_empty_system():
    """Tracing an empty system should require an explicit output plane."""
    system = SequentialSystem(())
    with pytest.raises(ValueError):
        system.trace_paraxial(-100.0, 5.0, draw=False)
    with pytest.raises(ValueError):
        system.trace_exact(-100.0, 5.0, draw=False)


def test_namespace_exports_are_available():
    """Sequential tracing helpers should be accessible in paraxial/exact namespaces."""
    assert hasattr(paraxial, "SequentialSystem")
    assert hasattr(paraxial, "trace_paraxial")
    assert hasattr(exact, "SequentialSystem")
    assert hasattr(exact, "trace_exact")


def test_trace_paraxial_draw_uses_one_color_across_segments(monkeypatch):
    """Paraxial trace drawing should keep one color for all propagated segments."""
    calls = []

    def fake_plot(*_args, **kwargs):
        calls.append(dict(kwargs))
        return []

    monkeypatch.setattr(ray.plt, "plot", fake_plot)

    SequentialSystem(_sample_surfaces()).trace_paraxial(-120.0, 10.0, z_plane=70.0, draw=True)

    assert len(calls) == 3
    colors = [kwargs.get("color") for kwargs in calls]
    assert colors[0] is not None
    assert colors[1] == colors[0]
    assert colors[2] == colors[0]


def test_trace_exact_draw_passes_kwargs_and_keeps_color(monkeypatch):
    """Exact trace drawing should forward kwargs and keep one color across segments."""
    calls = []

    def fake_plot(*_args, **kwargs):
        calls.append(dict(kwargs))
        return []

    monkeypatch.setattr(ray.plt, "plot", fake_plot)

    SequentialSystem(_sample_surfaces()).trace_exact(
        -120.0,
        10.0,
        z_plane=70.0,
        uvw_start=(0.0, 0.0, 1.0),
        draw=True,
        color="magenta",
        linewidth=1.75,
        linestyle="--",
    )

    assert len(calls) == 3
    for kwargs in calls:
        assert kwargs.get("color") == "magenta"
        assert kwargs.get("linewidth") == 1.75
        assert kwargs.get("linestyle") == "--"
