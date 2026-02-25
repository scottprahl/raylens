"""Regression checks extracted from docs/03c-thin-lens-natural-stop.ipynb."""

import matplotlib
import numpy as np
import pytest

from raylens import layout, ray, surface
from raylens.paraxial import thin

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@pytest.mark.parametrize(
    ("n_lens", "r1", "r2", "z_object", "s_ref"),
    [
        (1.5168, 40.0, -120.0, -np.inf, -14.09),
        (1.5168, 40.0, -120.0, -400.0, -3.96353),
        (1.5168, 40.0, -120.0, -300.0, -0.36),
        (1.5168, 40.0, -120.0, -800.0, -9.13),
        (1.5168, 51.68, 1e32, -np.inf, 11.17),
        (1.5168, 80.0, 300.0, -np.inf, 54.35),
        (1.5168, 40.0, -120.0, -200.0, 5.96),
        (1.5168, 40.0, -120.0, -100.0, 17.31),
    ],
)
def test_natural_stop_matches_oslo_references(n_lens, r1, r2, z_object, s_ref):
    """Natural-stop values in the notebook should track OSLO references."""
    lens = thin.Lens(n_lens, r1, r2, vertex=(-z_object if np.isfinite(z_object) else 0.0))
    assert lens.natural_stop(z_object) == pytest.approx(s_ref, abs=0.12)


def test_oshea_example_6d_ratio_and_shift_are_close():
    """O'Shea Example 6D uses a 4mm lens model; thin-lens outputs should be near it."""
    lens = thin.Lens(1.517, 40.0, -120.0)
    h = 10.0
    u0 = np.radians(10.0)
    f = lens.EFL()
    H = f * np.tan(np.radians(10.0))

    tsa = lens.TSC(-np.inf, h)
    scoma = lens.CC(-np.inf, h, H)

    thin_ratio = -scoma / tsa
    ref_ratio = -0.0231 / -0.1051
    thin_shift = h / u0 * thin_ratio
    ref_shift = h / u0 * ref_ratio

    assert thin_ratio == pytest.approx(ref_ratio, abs=0.03)
    assert thin_shift == pytest.approx(ref_shift, abs=2.0)


def test_min_spherical_case_matches_oslo_stop_shift():
    """Germanium MinSpherical example should preserve the cited OSLO stop shift."""
    f = 100.0
    mag = -2.0
    z_object = f / mag - f  # -150 mm
    lens = thin.MinSpherical(n_lens=4.0, f=f, z_object=z_object)
    assert lens.natural_stop(z_object) == pytest.approx(6.38, abs=0.01)


def test_draw_system_accepts_stop_argument_from_notebook_example():
    """draw_system(stop=...) should remain compatible with docs/03c examples."""
    n_lens = 1.5168
    z_object = -200.0
    lens = thin.Lens(n_lens, 40.0, -120.0, vertex=-z_object)
    stop_shift = lens.natural_stop(z_object)
    stop = surface.Stop(lens.vertex + stop_shift, 10.0)

    lens.draw_system(z_object, 10.0, stop=stop)
    lines = plt.gca().lines
    assert len(lines) > 0
    # With z_final omitted, draw_system() should treat z_start as z_object
    # relative to the lens vertex (legacy notebook behavior).
    assert lines[0].get_xdata()[0] == pytest.approx(z_object + lens.vertex)
    plt.close("all")


def test_stop_is_respected_for_finite_object_case_from_notebook():
    """Marginal (axial) ray should intersect the stop edge in the z_object=-100 case."""
    n_lens = 1.5168
    z_object = -100.0
    lens = thin.Lens(n_lens, 40.0, -120.0, vertex=-z_object)
    stop_shift = lens.natural_stop(z_object)
    stop = surface.Stop(lens.vertex + stop_shift, 10.0)

    z_start = z_object + lens.vertex
    u_start = layout.Thin(lens, stop=stop).starting_axial_angle(z_start)

    # Reproduce the paraxial propagation used by layout.Thin.trace().
    r = ray.Paraxial(z_start, 0.0, u_start)
    z_lens = lens.vertex
    r.move(z_lens - z_start, draw=False)
    r.bend(lens.front_surface())
    r.move(lens.t, draw=False)
    r.bend(lens.back_surface())
    r.move(stop.vertex - z_lens - lens.t, draw=False)

    assert abs(r.y) == pytest.approx(stop.D / 2, abs=1e-6)


def test_chief_ray_goes_through_stop_center_for_finite_object_case():
    """Chief ray should pass through stop center (y=0) when a stop is present."""
    n_lens = 1.5168
    z_object = -100.0
    y_object = 10.0
    lens = thin.Lens(n_lens, 40.0, -120.0, vertex=-z_object)
    stop_shift = lens.natural_stop(z_object)
    stop = surface.Stop(lens.vertex + stop_shift, 10.0)

    z_start = z_object + lens.vertex
    u_start = layout.Thin(lens, stop=stop).starting_chief_angle(z_start, y_object)

    # Reproduce the paraxial propagation used by layout.Thin.trace().
    r = ray.Paraxial(z_start, y_object, u_start)
    z_lens = lens.vertex
    r.move(z_lens - z_start, draw=False)
    r.bend(lens.front_surface())
    r.move(lens.t, draw=False)
    r.bend(lens.back_surface())
    r.move(stop.vertex - z_lens - lens.t, draw=False)

    assert r.y == pytest.approx(0.0, abs=1e-6)


def test_stop_before_lens_case_has_correct_marginal_and_chief_targets():
    """When stop lies before lens, marginal/chief rays should hit edge/center."""
    lens = thin.Simple(f=100.0, D=50.0)
    z_object = -225.0
    h_object = 20.0
    stop = surface.Stop(-50.0, 30.0)
    z_start = z_object + lens.vertex

    system = layout.Thin(lens, stop=stop)

    # Axial (marginal) ray from object base should hit +edge of stop.
    u_axial = system.starting_axial_angle(z_start)
    ray_axial = ray.Paraxial(z_start, 0.0, u_axial)
    ray_axial.move(stop.vertex - z_start, draw=False)
    assert ray_axial.y == pytest.approx(stop.D / 2, abs=1e-6)

    # Chief ray from object tip should pass through stop center.
    u_chief = system.starting_chief_angle(z_start, h_object)
    ray_chief = ray.Paraxial(z_start, h_object, u_chief)
    ray_chief.move(stop.vertex - z_start, draw=False)
    assert ray_chief.y == pytest.approx(0.0, abs=1e-6)
