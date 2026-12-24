"""Tests of Amici and Bravais lenses."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import ray, thick, two_lenses


@pytest.mark.parametrize("n", [1.5168, 1.8])
def test_amici_magnifies_an_object_in_contact(n):
    """The magnification is the square of the index."""
    R = 3.0
    lens = thick.Amici(n, R, vertex=2.0)
    assert np.isclose(lens.t, R + R / n)
    assert np.isclose(lens.transverse_magnification(0), n**2)
    # the distances of the object and its image from the center are R/n and R*n
    center = lens.t - R
    assert np.isclose(center, R / n)
    assert np.isclose(lens.image_distance(0), center - n * R)


@pytest.mark.parametrize("n_before, z_object", [(1.0, 0.0), (1.5168, -0.5)])
def test_amici_image_is_perfect_for_large_angles(n_before, z_object):
    """Every exact ray appears to come from the same point."""
    lens = thick.Amici(1.5168, 3.0, z_object=z_object, n_before=n_before)
    z_image = lens.image_distance(z_object)
    for degrees in (1, 30, 60):
        angle = np.radians(degrees)
        r = ray.Exact((0, 0, z_object), (0, np.sin(angle), np.cos(angle)))
        if z_object < 0:
            # the oil has the same index as the lens
            r.move_to_plane(0, draw=False)
        r.move_and_bend(lens.back_surface(), lens.t - r.z, draw=False)
        assert np.isclose(r.z - r.y * r.w / r.v, z_image)
        # the slope is reduced by the index: this is the sine condition
        assert np.isclose(r.v, np.sin(angle) / 1.5168)


def test_amici_aberrations():
    """Only the flat face adds aberrations, and it does not when oil matches the lens."""
    oil = thick.Amici(1.5168, 3.0, z_object=-0.5, n_before=1.5168)
    smith = oil.aberrations(-0.5, 0.3, 0.2)
    assert np.allclose(smith[:3], 0, atol=1e-14)
    assert abs(smith[3]) > 1e-4

    dry = thick.Amici(1.5168, 3.0, z_object=-0.5)
    assert np.isclose(dry.transverse_magnification(-0.5), 1.5168**2)
    assert abs(dry.TSC(-0.5, 0.3)) > 1e-3

    with pytest.raises(ValueError, match="cannot be 0"):
        thick.Amici(1.5168, 3.0).aberrations(0, 0.3, 0.2)


@pytest.mark.parametrize("z_object", [0.0, -2.0])
def test_amici_drawing(z_object):
    """The outline is a circle that is cut off by the flat face."""
    R = 3.0
    lens = thick.Amici(1.5, R, z_object=z_object, vertex=1.0)
    pts = lens.polygon().get_xy()
    assert np.isclose(pts[:, 0].min(), 1.0 if z_object == 0 else pts[0, 0])
    assert np.allclose(pts[0], [1.0, -lens.D / 2])
    assert np.isclose(pts[:, 0].max(), 1.0 + lens.t)
    assert np.allclose(np.hypot(pts[:, 0] - (1.0 + lens.t - R), pts[:, 1]), R)
    _, ax = plt.subplots()
    lens.draw(ax)
    assert len(ax.patches) == 1
    plt.close("all")


@pytest.mark.parametrize("args, message", [((-3.0, 0.0), "positive"), ((3.0, 1.0), "front"), ((3.0, -9.0), "far")])
def test_impossible_amici_lenses(args, message):
    """The radius is positive, and the object is near the flat face."""
    with pytest.raises(ValueError, match=message):
        thick.Amici(1.5, *args)


@pytest.mark.parametrize("m", [1.4, 0.7, 1.0, -0.5])
@pytest.mark.parametrize("z_object", [60.0, -40.0])
def test_bravais(m, z_object):
    """The image is at the same place as the object, and has the requested size."""
    lens = thick.Bravais(1.5, m, 10.0, z_object)
    assert np.isclose(lens.image_distance(z_object), z_object)
    assert np.isclose(lens.transverse_magnification(z_object), m)

    d = 20.0
    f1, f2 = two_lenses.bravais(m, d, z_object)
    assert np.isclose(two_lenses.image_distance(f1, f2, d, z_object), z_object)
    assert np.isclose(two_lenses.transverse_magnification(f1, f2, d, z_object), m)

    # follow a ray from the top of the object
    y, u = lens.front_surface().refract_and_move(2.0 - 0.01 * z_object, 0.01, 10.0)
    y, _ = lens.back_surface().refract_and_move(y, u, z_object - 10.0)
    assert np.isclose(y, 2.0 * m)


@pytest.mark.parametrize("m", [1.5, 0.8])
def test_bravais_matches_smith(m):
    """Powers from section 13.9 of Modern Optical Engineering."""
    d, s = 30.0, 100.0
    k = d / s
    f1, f2 = two_lenses.bravais(m, d, s)
    assert np.isclose(1 / f1, (m - 1) * (1 - k) / (m * d))
    assert np.isclose(1 / f2, (1 - m) / ((1 - k) * d))


def test_bravais_that_does_nothing():
    """Two lenses without power do not change the image."""
    assert two_lenses.bravais(1, 20.0, 60.0) == (np.inf, np.inf)


@pytest.mark.parametrize(
    "args, message",
    [
        ((1.5, 0.0, 60.0), "distance"),
        ((0, 20.0, 60.0), "zero"),
        ((1.5, 20.0, 0.0), "surface"),
        ((2, 20.0, 20.0), "surface"),
    ],
)
def test_impossible_bravais_systems(args, message):
    """The lenses must be apart, and the image cannot be on a lens."""
    with pytest.raises(ValueError, match=message):
        two_lenses.bravais(*args)
