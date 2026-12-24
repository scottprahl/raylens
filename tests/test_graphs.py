"""Tests of ray fans, marginal rays, and drawings of the Thorlabs catalog."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import layout, mirror, surface, thick, thin
from raylens.sequential import trace_exact

CROWN = thick.Lens(1.517, 40.0, -120.0, 4.0, vertex=3)
SYSTEMS = [
    CROWN,
    thick.Thorlabs("LA1509"),
    thick.Lens(1.6, 60.0, -90.0, 5.0, n_before=1.1, n_after=1.33),
    mirror.Spherical(-200.0, vertex=5),
    mirror.Conic(150.0, -2.0),
]


@pytest.fixture(autouse=True)
def close_figures():
    """Start and end every test without figures."""
    plt.close("all")
    yield
    plt.close("all")


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("z_object", [-np.inf, -400.0])
@pytest.mark.parametrize("z_stop", [0.0, -30.0, 2.0, 20.0])
def test_small_fan(system, z_object, z_stop):
    """Third-order and exact fans agree for small apertures and fields."""
    scale = 3e-3
    args = (z_object, 10 * scale, 6 * scale, z_stop)
    tan_u, error = system.ray_fan(*args)
    exact_tan_u, exact = system.ray_fan(*args, exact=True)
    assert np.allclose(tan_u, exact_tan_u, rtol=1e-3, atol=1e-6)
    assert np.allclose(error / scale**3, exact / scale**3, atol=2e-3 * np.max(np.abs(error)) / scale**3)


def test_fan_on_axis():
    """The end of the fan is the spherical aberration, and exact rays agree with trace_exact()."""
    lens = thick.Lens(1.517, 40.0, -120.0, 4.0)
    tan_u, error = lens.ray_fan(-np.inf, 10.0)
    assert np.isclose(error[-1], lens.TSC(-np.inf, 10.0))
    assert np.isclose(tan_u[-1], lens.u_k_prime(-np.inf, 10.0))
    assert np.allclose(error, -error[::-1])

    _, exact = lens.ray_fan(-np.inf, 10.0, exact=True, N=5)
    surfaces = [lens.front_surface(), lens.back_surface()]
    ray = trace_exact(-10.0, 10.0, surfaces, z_plane=lens.image_distance(-np.inf), uvw_start=(0, 0, 1))
    assert np.isclose(exact[-1], ray.y)


def test_paraboloid_has_a_flat_fan():
    """All exact rays from a distant point on the axis meet at the focal point."""
    _, error = mirror.Parabolic(100.0).ray_fan(-np.inf, 60.0, exact=True)
    assert np.allclose(error, 0, atol=1e-12)


def test_rays_that_miss():
    """Rays outside of the surface are not a number."""
    _, error = thick.Lens(1.5, 10.0, np.inf, 5.0).ray_fan(-np.inf, 12.0, exact=True)
    assert np.isnan(error[0]) and np.isnan(error[-1])
    assert np.isfinite(error[50])


def test_fan_errors():
    """Thin lenses have no exact rays."""
    lens = thin.Lens(1.517, 40.0, -120.0)
    with pytest.raises(ValueError, match="thick lens or a mirror"):
        lens.ray_fan(-np.inf, 10.0, exact=True)
    with pytest.raises(ValueError, match="must be positive"):
        lens.ray_fan(-np.inf, 0)


@pytest.mark.parametrize("system, lines", [(CROWN, 4), (thin.Lens(1.5, 50.0, -50.0), 3), (mirror.Spherical(-200.0), 4)])
def test_draw_ray_fan(system, lines):
    """The ray through the top of the lens is on the right, also when two fans are drawn."""
    for H in (0, 5.0):
        system.draw_ray_fan(-np.inf, 10.0, H)
        axis = plt.gca()
        tan_u, _ = system.ray_fan(-np.inf, 10.0, H)
        pixels = axis.transData.transform([(tan_u[0], 0), (tan_u[-1], 0)])
        assert pixels[1, 0] > pixels[0, 0]
    assert len(axis.lines) == 2 * lines


def dotted_lines():
    """Return the dotted lines of the current axis."""
    return [line for line in plt.gca().lines if line.get_linestyle() == ":"]


@pytest.mark.parametrize("lens", [thin.Lens(1.5, 100.0, -100.0, D=20), thick.Lens(1.5, 100.0, -100.0, 5.0, D=20)])
def test_marginal_rays_of_lens(lens):
    """Marginal rays go through both edges of the lens to the image, and are only drawn when requested."""
    lens.draw_object_image(-300.0, 10.0)
    assert not dotted_lines()
    lens.draw_object_image(-300.0, 10.0, marginal=True)
    points = np.concatenate([line.get_xydata() for line in dotted_lines()])
    for edge in (-10, 10):
        assert np.any(np.all(np.isclose(points, [0, edge]), axis=1))

    lens.draw_system(-300.0, 10.0, 200.0, marginal=True)
    assert len(dotted_lines()) == 6


def test_marginal_rays_with_stop():
    """The stop limits the marginal rays."""
    lens = thin.Lens(1.5, 100.0, -100.0, D=40)
    lens.draw_system(-300.0, 10.0, stop=surface.Stop(-100.0, 10.0), marginal=True)
    heights = [np.interp(-100, *line.get_xydata().T) for line in dotted_lines() if line.get_xdata()[0] == -300]
    assert np.allclose(sorted(heights), [-5, 5])


def test_marginal_rays_of_mirror():
    """The marginal rays of a mirror return to the image."""
    m = mirror.Spherical(-200.0, D=40)
    layout.Spherical(m).draw_object_image(-300.0, 10.0, marginal=True)
    points = np.concatenate([line.get_xydata() for line in dotted_lines()])
    assert np.any(np.all(np.isclose(points, [0, 20]), axis=1))
    assert np.any(np.all(np.isclose(points, [0, -20]), axis=1))


def test_draw_catalog():
    """Lenses do not overlap, and have a label."""
    names = ["LD2746", "LE1076", "LBF254-050"]
    thick.Thorlabs.draw_catalog(names)
    axis = plt.gca()
    edges = [patch.get_extents().transformed(axis.transData.inverted()).intervalx for patch in axis.patches]
    assert all(left[1] < right[0] for left, right in zip(edges, edges[1:]))
    labels = [text.get_text() for text in axis.texts]
    assert labels[1] == "LE1076, positive meniscus\nD=50.8 mm, f=99 mm"
    assert "best form" in labels[2]

    plt.figure()
    thick.Thorlabs.draw_catalog("LD")
    assert len(plt.gca().patches) == 8
    with pytest.raises(ValueError, match="no Thorlabs lenses"):
        thick.Thorlabs.draw_catalog("XX")
