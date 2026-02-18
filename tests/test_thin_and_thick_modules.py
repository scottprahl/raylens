"""Tests for thin and thick lens modules."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import thick, thin


@pytest.fixture(autouse=True)
def _close_figures():
    """Close matplotlib figures between tests."""
    yield
    plt.close("all")


def test_thin_lens_core_properties_and_raytrace():
    """Thin lens should satisfy core paraxial identities and raytrace output shapes."""
    lens = thin.Lens(n_lens=1.5, R1=100.0, R2=-100.0, vertex=10.0, D=20.0)

    assert np.isclose(lens.power(), 10.0)
    assert np.isclose(lens.EFL(), 100.0)
    assert np.isclose(lens.BFL(), 100.0)
    assert np.isclose(lens.FFL(), -100.0)
    assert np.isclose(lens.shape(), 0.0)

    pts = lens.cardinal_points()
    assert len(pts) == 6
    assert np.isclose(pts[0], -90.0)
    assert np.isclose(pts[-1], 110.0)

    z_image = lens.image_distance(-200.0)
    assert np.isclose(z_image, 200.0)
    assert np.isclose(lens.object_distance(z_image), -200.0)
    assert np.isclose(lens.transverse_magnification(-200.0), -1.0)
    assert np.isclose(lens.longitudinal_magnification(-200.0), 1.0)

    z, y = lens.raytrace(z_start=-200.0, y_start=10.0, u_start=0.0, z_final=200.0)
    assert np.allclose(z, np.array([-200.0, 10.0, 200.0]))
    assert len(y) == 3


def test_thin_lens_aberration_and_blur_interfaces():
    """Thin-lens aberration methods should return finite arrays/scalars."""
    lens = thin.Simple(f=100.0, vertex=0.0)
    z_object = -300.0
    h_lens = 10.0
    H = 5.0

    ab_smith = lens.aberrations(z_object, h_lens, H, seidel=False)
    ab_seidel = lens.aberrations(z_object, h_lens, H, seidel=True)
    assert ab_smith.shape == (5,)
    assert ab_seidel.shape == (5,)
    assert np.all(np.isfinite(ab_smith))
    assert np.all(np.isfinite(ab_seidel))

    ab_stop = lens.aberrations_with_stop(z_object, h_lens, H, z_stop=-50.0, seidel=False)
    assert ab_stop.shape == (5,)
    assert np.all(np.isfinite(ab_stop))

    blurs = lens.blurs(z_object, h_lens, H)
    assert blurs.shape == (4,)
    assert np.all(blurs >= 0)


def test_thin_lens_constructors_and_surfaces():
    """Thin-lens convenience constructors should produce valid lens objects."""
    simple = thin.Simple(f=100.0, vertex=5.0)
    shaped = thin.Shaped(n_lens=1.5, f=100.0, shape=0.0, vertex=5.0)
    coma_free = thin.ComaFree(n_lens=1.5, f=100.0, z_object=-300.0, vertex=5.0)
    min_spherical = thin.MinSpherical(n_lens=1.5, f=100.0, z_object=-300.0, vertex=5.0)
    aplanatic = thin.Aplanatic(f=100.0, z_object=-50.0, vertex=5.0)

    for lens in (simple, shaped, coma_free, min_spherical, aplanatic):
        s1 = lens.front_surface()
        s2 = lens.back_surface()
        assert np.isclose(s1.vertex, lens.vertex)
        assert np.isclose(s2.vertex, lens.vertex)
        assert np.isfinite(lens.EFL())


def test_thin_aplanatic_requires_finite_object_distance():
    """Thin aplanatic design should reject +/-infinity object distances."""
    with pytest.raises(ValueError, match="finite object distance"):
        thin.Aplanatic(f=100.0, z_object=np.inf)

    with pytest.raises(ValueError, match="finite object distance"):
        thin.Aplanatic(f=100.0, z_object=-np.inf)


def test_thin_lens_diameter_auto_and_override():
    """Thin lens should support explicit D and automatic D when omitted."""
    auto = thin.Simple(f=100.0)
    expected_auto = 2 * abs(100.0) * np.sin(np.radians(15.0))
    assert np.isclose(auto.D, expected_auto)

    fixed = thin.Simple(f=100.0, D=40.0)
    assert np.isclose(fixed.D, 40.0)

    with pytest.raises(ValueError):
        thin.Simple(f=100.0, D=250.0)

    with pytest.raises(ValueError):
        thin.Simple(f=100.0, auto_half_angle_deg=95.0)


def test_thin_lens_draw_helpers_smoke():
    """Thin-lens plotting helpers should run without raising."""
    lens = thin.Simple(f=75.0, vertex=10.0)
    fig, ax = plt.subplots()
    lens.draw(ax, text="Lens")
    assert len(ax.lines) > 0

    lens.draw_system(z_start=-250.0, y_start=20.0, z_final=200.0, rays=True)
    lens.draw_object_image(z_object=-250.0, y_object=20.0, _rays=True, _virtual=True)


def test_thick_lens_core_properties_and_surfaces():
    """Thick lens should satisfy core paraxial identities and build surfaces correctly."""
    lens = thick.Lens(n_lens=1.5, R1=0.1, R2=-0.1, t=0.01, vertex=0.02, D=0.025)
    phi = (1.5 - 1.0) / 0.1 + (1.0 - 1.5) / (-0.1) - 0.01 * ((1.5 - 1.0) / 0.1) * ((1.0 - 1.5) / (-0.1)) / 1.5
    assert np.isclose(lens.power(), phi)
    assert np.isclose(lens.EFL(), 1 / phi)

    pts = lens.cardinal_points()
    assert len(pts) == 6
    assert np.isinf(pts[1])

    s1 = lens.front_surface()
    s2 = lens.back_surface()
    assert np.isclose(s1.vertex, 0.02)
    assert np.isclose(s2.vertex, 0.03)

    z_object = -0.3
    z_image = lens.image_distance(z_object)
    phi_lens = lens.power()
    expected_object = lens.n_before / (lens.n_after / z_image - phi_lens)
    assert np.isclose(lens.object_distance(z_image), expected_object)
    assert np.isclose(lens.axial_magnification(z_object), z_image**2 / z_object**2)


def test_thick_lens_polygon_draw_and_constructors():
    """Thick-lens plotting and constructor helpers should run without raising."""
    lens = thick.Lens(n_lens=1.5, R1=0.1, R2=-0.1, t=0.01, vertex=0.0, D=0.025)
    poly = lens.polygon()
    assert poly.get_xy().shape[0] > 0

    fig, ax = plt.subplots()
    lens.draw(ax)
    assert len(ax.patches) >= 1

    lens.draw_system(z_start=-0.3, y_start=0.02, z_final=0.2, rays=True)
    lens.draw_object_image(z_object=-0.3, y_object=0.02, _rays=True, _virtual=True)

    coma_free = thick.ComaFree(n_lens=1.5, f=0.1, t=0.005, z_object=-0.3, vertex=0.0)
    min_spherical = thick.MinSpherical(n_lens=1.5, f=0.1, t=0.005, z_object=-0.3, vertex=0.0)
    aplanatic = thick.Aplanatic(f=0.1, z_object=-0.3, t=0.005, vertex=0.0)
    thorlabs = thick.Thorlabs("LA1026", vertex=0.0)

    for built in (coma_free, min_spherical, aplanatic, thorlabs):
        assert np.isfinite(built.EFL())


def test_thick_aplanatic_requires_finite_object_distance():
    """Thick aplanatic design should reject +/-infinity object distances."""
    with pytest.raises(ValueError, match="finite object distance"):
        thick.Aplanatic(f=0.1, z_object=np.inf, t=0.005, vertex=0.0)

    with pytest.raises(ValueError, match="finite object distance"):
        thick.Aplanatic(f=0.1, z_object=-np.inf, t=0.005, vertex=0.0)
