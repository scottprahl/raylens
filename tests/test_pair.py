"""Tests of pairs of lens objects."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import layout, thick, thin, two_lenses
from raylens.two_lenses import Pair

CROWN = thick.Lens(1.5168, 61.0, -44.0, 6.0, abbe=64.17)
FLINT = thick.Lens(1.62, -44.0, -130.0, 2.5, abbe=36.37, vertex=8.0)
DOUBLET = Pair(CROWN, FLINT)
FIRST_ORDER = ["image_distance", "object_distance", "transverse_magnification", "axial_magnification"]


@pytest.mark.parametrize("f1, f2, d", [(100.0, 200.0, 50.0), (100.0, 200.0, 800.0), (-60.0, 120.0, 120.0)])
def test_same_as_functions(f1, f2, d):
    """Objects and functions agree for thin lenses."""
    pair = Pair.from_focal_lengths(f1, f2, d, vertex=7)
    for name in ("power", "EFL", "BFL", "FFL", "hiatus"):
        assert np.isclose(getattr(pair, name)(), getattr(two_lenses, name)(f1, f2, d), atol=1e-9)
    for name in FIRST_ORDER:
        assert np.isclose(getattr(pair, name)(-170.0), getattr(two_lenses, name)(f1, f2, d, -170.0))
    assert np.allclose(pair.cardinal_points() - 7, two_lenses.cardinal_points(f1, f2, d), atol=1e-9)


def test_two_halves_of_a_lens():
    """A thick lens that is cut by a flat surface has not changed."""
    whole = thick.Lens(1.6, 60.0, -90.0, 5.0, n_before=1.1, n_after=1.33, vertex=3, abbe=40)
    front = thick.Lens(1.6, 60.0, np.inf, 2.0, n_before=1.1, n_after=1.6, vertex=3, abbe=40)
    back = thick.Lens(1.6, np.inf, -90.0, 3.0, n_before=1.6, n_after=1.33, vertex=5, abbe=40)
    pair = Pair(front, back)
    assert np.allclose(pair.cardinal_points(), whole.cardinal_points())
    for name in FIRST_ORDER:
        assert np.isclose(getattr(pair, name)(-200.0), getattr(whole, name)(-200.0))
    for z_stop in (-20.0, 1.0, 4.0, 30.0):
        args = (-200.0, 5.0, 3.0, z_stop)
        assert np.allclose(pair.aberrations_with_stop(*args), whole.aberrations_with_stop(*args))
    assert np.isclose(pair.natural_stop(-200.0), whole.natural_stop(-200.0))


def test_oslo_triplet():
    """Smith's triplet from chapter 6, with the stop at the first surface."""
    n1, n2 = 1.61272, 1.64769
    lens1 = thick.Lens(n1, 37.4, -341.48, 5.9)
    lens2 = thick.Lens(n2, -42.65, 36.4, 2.5, vertex=5.9 + 12.93)
    lens3 = thick.Lens(n1, 204.52, -37.05, 5.9, vertex=5.9 + 12.93 + 2.5 + 11.85)
    oslo = [-0.186555, -0.100206, -0.007345, -0.109694, 0.126753]
    for triplet in (Pair(Pair(lens1, lens2), lens3), Pair(lens1, Pair(lens2, lens3))):
        H = triplet.EFL() * np.radians(12.032)
        assert np.allclose(triplet.aberrations(-np.inf, 14.6, H), oslo, atol=5e-5)


@pytest.mark.parametrize("z_stop", [-20.0, 0.0, 3.0, 7.0, 9.0, 40.0])
@pytest.mark.parametrize("z_object", [-np.inf, -300.0])
def test_exact_rays(z_object, z_stop):
    """Third-order aberrations agree with exact rays close to the axis, for a stop in any space."""
    scale = 3e-3
    args = (z_object, 10 * scale, 6 * scale, z_stop)
    _, error = DOUBLET.ray_fan(*args)
    _, exact = DOUBLET.ray_fan(*args, exact=True)
    assert np.allclose(error / scale**3, exact / scale**3, atol=2e-3 * np.max(np.abs(error)) / scale**3)


def test_axial_and_lateral_color():
    """Color agrees with the images for two different indices."""

    def doublet(sign):
        """Return the doublet for the C line (-1) or the F line (+1)."""
        crown = thick.Lens(1.5168 + sign * 1e-3 * 0.5168 / 64.17 / 2, 61.0, -44.0, 6.0)
        return Pair(crown, thick.Lens(1.62 + sign * 1e-3 * 0.62 / 36.37 / 2, -44.0, -130.0, 2.5, vertex=8.0))

    z = -300.0
    blue, red = doublet(1), doublet(-1)
    shift = (blue.image_distance(z) - red.image_distance(z)) / 1e-3
    assert np.isclose(DOUBLET.LchC(z, 10.0), shift, rtol=1e-4)

    # heights of the chief rays in the image plane
    z_image = DOUBLET.image_distance(z)

    def height(pair):
        surfaces = [pair.front.front_surface(), pair.front.back_surface()]
        surfaces += [pair.back.front_surface(), pair.back.back_surface()]
        y, u = 0.0, 0.01
        for s, following in zip(surfaces, [*[s.vertex for s in surfaces[1:]], z_image]):
            y, u = s.refract_and_move(y, u, following - s.vertex)
        return y

    lateral = (height(blue) - height(red)) / 1e-3
    assert np.isclose(DOUBLET.TchC(z, 10.0, height(DOUBLET)), lateral, rtol=1e-4)


def test_natural_stop():
    """There is no coma with the stop at the natural stop."""
    z_stop = DOUBLET.natural_stop(-np.inf)
    a = DOUBLET.aberrations_with_stop(-np.inf, 10.0, 6.0, z_stop)
    assert abs(a[1]) < 1e-12 < abs(DOUBLET.aberrations(-np.inf, 10.0, 6.0)[1])


def test_afocal_pair():
    """A telescope has no power, and its image of a distant object is at infinity."""
    pair = Pair.from_focal_lengths(200.0, 25.0, 225.0)
    assert pair.power() == 0
    assert np.isinf(pair.EFL())
    assert np.isinf(pair.image_distance(-np.inf))
    assert np.isclose(pair.transverse_magnification(-1000.0), -25 / 200)


def test_bravais():
    """The image is where the object is."""
    pair = Pair.bravais(1.5, 30.0, 100.0, vertex=50)
    assert np.isclose(pair.image_distance(100.0), 100)
    assert np.isclose(pair.transverse_magnification(100.0), 1.5)


def test_moving_a_lens():
    """The pair follows its lenses."""
    pair = Pair.from_focal_lengths(100.0, 200.0, 50.0)
    pair.back.vertex = 80.0
    assert pair.separation() == 80
    assert np.isclose(pair.EFL(), two_lenses.EFL(100.0, 200.0, 80.0))


def test_errors():
    """Impossible pairs and drawings raise an error."""
    with pytest.raises(ValueError, match="behind the first lens"):
        Pair(FLINT, CROWN)
    with pytest.raises(ValueError, match="index behind the first lens"):
        Pair(CROWN, thick.Lens(1.5, 50.0, -50.0, 2.0, n_before=1.33, vertex=20))
    with pytest.raises(ValueError, match="thick lens"):
        Pair(CROWN, thin.Simple(50.0, vertex=20)).ray_fan(-np.inf, 5.0, exact=True)
    for z_object in (-np.inf, 10.0):
        with pytest.raises(ValueError, match="finite distance"):
            DOUBLET.draw_object_image(z_object, 5.0)


@pytest.mark.parametrize("z_object, dotted", [(-300.0, 0), (-40.0, 3), (-100.0, 0)])
def test_drawing(z_object, dotted):
    """All rays from the top of the object meet at the image, which may be virtual."""
    pair = Pair(thin.Simple(200.0, D=20), thin.Simple(200.0, D=20))
    pair = Pair(pair, thin.Simple(1e9, vertex=10, D=20))
    pair.draw_object_image(z_object, 5.0)
    lines = [line for line in plt.gca().lines if line.get_color() in ("green", "blue", "red")]
    assert len([line for line in lines if line.get_linestyle() == ":"]) == dotted
    if z_object != -100:
        ends = [line.get_xydata()[-1] for line in (lines if not dotted else lines[1::2])]
        z_image, mag = pair.image_distance(z_object), pair.transverse_magnification(z_object)
        assert np.allclose(ends, [[z_image, 0], [z_image, 5 * mag], [z_image, 5 * mag]], atol=1e-4)
    plt.close("all")


def test_layout_agrees():
    """The sum over surfaces in layout gives the same aberrations."""
    n = np.array([1, 1.5168, 1, 1.62, 1, 1])
    R = np.array([np.inf, 61.0, -44.0, -44.0, -130.0, np.inf])
    d = np.array([-1e9, 6.0, 2.0, 2.5, DOUBLET.image_distance(-np.inf) - DOUBLET.t, 0])
    y_a, u_a = layout.yu_raytrace(n, R, d, 10.0, 0)
    y_c, u_c = layout.yu_raytrace(n, R, d, 0.05e9, 0.05)
    expected = layout.aberrations(n, R, y_a, u_a, y_c, u_c)
    assert np.allclose(DOUBLET.aberrations(-np.inf, 10.0, y_c[-1]), expected, rtol=1e-4)
