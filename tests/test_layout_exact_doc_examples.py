"""Regression tests for layout/exact pathways and documented API examples."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from raylens import SequentialSystem, layout, ray, surface, thin


def _dotted_line_count(ax):
    """Count dotted back-projection lines on a matplotlib axis."""
    return sum(line.get_linestyle() == ":" for line in ax.lines)


def test_layout_spherical_virtual_toggle_controls_back_projections():
    """layout.Spherical should draw extra dotted lines when virtual=True."""
    s = surface.Spherical(n_before=1.0, n_after=1.5, R=-40.0, vertex=10.0)
    assert s.image_distance(-200.0) + s.vertex < s.vertex  # virtual image

    system = layout.Spherical(s)
    system.draw_object_image(z_object=-200.0, y_object=20.0, rays=True, virtual=False)
    dotted_without_virtual = _dotted_line_count(plt.gca())
    plt.close("all")

    system = layout.Spherical(s)
    system.draw_object_image(z_object=-200.0, y_object=20.0, rays=True, virtual=True)
    dotted_with_virtual = _dotted_line_count(plt.gca())
    plt.close("all")

    assert dotted_without_virtual == 0
    assert dotted_with_virtual >= 2


def test_layout_thin_virtual_toggle_controls_back_projections_nonzero_vertex():
    """layout.Thin should support virtual-image drawing with nonzero lens vertex."""
    lens = thin.Simple(f=-80.0, vertex=30.0)
    assert lens.image_distance(-120.0) + lens.vertex < lens.vertex  # virtual image

    system = layout.Thin(lens)
    system.draw_object_image(z_object=-120.0, y_object=12.0, rays=True, virtual=False)
    dotted_without_virtual = _dotted_line_count(plt.gca())
    plt.close("all")

    system = layout.Thin(lens)
    system.draw_object_image(z_object=-120.0, y_object=12.0, rays=True, virtual=True)
    dotted_with_virtual = _dotted_line_count(plt.gca())
    plt.close("all")

    assert dotted_without_virtual == 0
    assert dotted_with_virtual >= 2


def test_sequential_nonzero_vertices_default_output_plane_for_pair():
    """SequentialSystem should infer output planes correctly for nonzero vertices."""
    surfaces = (
        surface.Spherical(1.0, 1.5, R=120.0, vertex=25.0),
        surface.Spherical(1.5, 1.0, R=-120.0, vertex=34.0),
    )
    system = SequentialSystem(surfaces)

    paraxial_ray = system.trace_paraxial(z_object=-140.0, h_ray=9.0, draw=False)
    exact_ray = system.trace_exact(z_object=-140.0, h_ray=9.0, draw=False)

    expected_z_plane = 34.0 + (34.0 - 25.0)
    assert np.isclose(paraxial_ray.z, expected_z_plane)
    assert np.isclose(exact_ray.z, expected_z_plane)


def test_exact_and_paraxial_paths_stay_close_for_small_angle_system():
    """Exact/paraxial traces should remain close for weak, small-angle systems."""
    surfaces = (
        surface.Spherical(1.0, 1.5, R=300.0, vertex=20.0),
        surface.Spherical(1.5, 1.0, R=-300.0, vertex=28.0),
    )
    system = SequentialSystem(surfaces)
    z_plane = 120.0

    paraxial_ray = system.trace_paraxial(z_object=-200.0, h_ray=2.0, z_plane=z_plane, draw=False)
    exact_ray = system.trace_exact(z_object=-200.0, h_ray=2.0, z_plane=z_plane, draw=False)

    assert np.isclose(paraxial_ray.z, z_plane)
    assert np.isclose(exact_ray.z, z_plane)
    assert abs(exact_ray.y - paraxial_ray.y) < 0.1


def test_doc_example_surface_and_ray_snippets_run():
    """Representative ray/surface examples from module docs should execute."""
    s = surface.Spherical(n_before=1.0, n_after=1.5, R=100.0, vertex=12.0)
    assert np.isclose(s.power(), 0.005)
    assert np.isclose(s.EFL(), 200.0)

    paraxial_ray = ray.Paraxial(z=-38.0, y=8.0, u=0.0)
    paraxial_ray.move(50.0, draw=False)
    paraxial_ray.bend(s)
    paraxial_ray.move(40.0, draw=False)
    assert np.isclose(paraxial_ray.z, 52.0)

    exact_surface = surface.Spherical(n_before=1.0, n_after=1.5, R=80.0, vertex=5.0)
    exact_ray = ray.Exact(xyz=(0.0, 0.0, -30.0), uvw=(0.0, 0.0, 1.0))
    exact_ray.move_and_bend(exact_surface, t=35.0, draw=False)
    assert np.isclose(exact_ray.z, 5.0)
    assert np.isclose(exact_ray.w, 1.0)


def test_doc_example_layout_snippets_run():
    """Representative layout examples from docs should execute without API drift."""
    spherical_system = layout.Spherical(surface.Spherical(1.0, 1.5, R=100.0, vertex=10.0))
    spherical_system.draw_system(z_start=-200.0, y_start=15.0, z_final=220.0, rays=True)
    assert spherical_system.axis is not None
    assert len(spherical_system.axis.lines) > 0
    plt.close("all")

    thin_system = layout.Thin(thin.Simple(f=75.0, vertex=10.0))
    thin_system.draw_object_image(z_object=-250.0, y_object=20.0, rays=True, virtual=True)
    assert len(plt.gca().lines) > 0
    plt.close("all")
