"""Tests of Galilean and Newtonian telescopes."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import telescope, thin, two_lenses

INCH = 25.4


def test_galilean_matches_smith():
    """Example 13.1 of Modern Optical Engineering has a magnification of 4 and a length of 10 inches."""
    scope = telescope.Galilean.from_length(4, 10 * INCH, 1 * INCH)
    assert np.isclose(scope.f_objective, 13.33 * INCH, rtol=1e-3)
    assert np.isclose(scope.f_eyepiece, -3.33 * INCH, rtol=2e-3)
    assert np.isclose(scope.magnification(), 4)
    assert np.isclose(scope.length(), 10 * INCH)
    assert np.isclose(scope.field_of_view(), 0.025, rtol=1e-3)

    inverting = telescope.Telescope.from_length(-4, 10 * INCH, 1 * INCH)
    assert np.isclose(inverting.f_objective, 8 * INCH)
    assert np.isclose(inverting.f_eyepiece, 2 * INCH)


@pytest.mark.parametrize("f_eyepiece", [-50.0, 20.0])
def test_parallel_rays_stay_parallel(f_eyepiece):
    """The slope changes by the magnification, and the beam width by its inverse."""
    scope = telescope.Telescope(200.0, f_eyepiece, 30.0)
    m = scope.magnification()
    y, u = scope.trace(np.array([-15.0, 0.0, 15.0]), 0.01)
    assert np.allclose(u, m * 0.01)
    assert np.isclose(abs(y[2] - y[0]), scope.exit_pupil_diameter())
    assert np.isclose(two_lenses.power(200.0, f_eyepiece, scope.length()), 0)

    # the exit pupil is the image of the objective, so the central ray crosses the axis there
    y, u = scope.trace(0.0, 0.01)
    assert np.isclose(y + u * scope.eye_relief(), 0)
    assert np.isclose(scope.eye_relief(), thin.Simple(f_eyepiece).image_distance(-scope.length()))
    assert np.isclose(scope.eye_relief(), (1 / m - 1) * f_eyepiece * -1)


@pytest.mark.parametrize("eye_distance", [0.0, 5.0, 20.0])
def test_galilean_field(eye_distance):
    """The ray at the edge of the field passes the edge of the objective and the center of the pupil."""
    scope = telescope.Galilean(200.0, -50.0, 30.0)
    u = np.tan(scope.field_of_view(eye_distance) / 2)
    y, u = scope.trace(-15.0, u)
    assert np.isclose(y + u * eye_distance, 0)


def test_focus_on_a_nearby_object():
    """The image of the objective is at the focal point of the eyepiece."""
    scope = telescope.Galilean(200.0, -50.0, 30.0)
    assert np.isclose(200.0 + scope.focus_shift(-3000.0), thin.Simple(200.0).image_distance(-3000.0))
    assert scope.focus_shift(-np.inf) == 0


@pytest.mark.parametrize("angle", [0.0, 0.002, -0.004])
def test_newtonian_rays(angle):
    """Exact rays leave parallel to each other, and magnified."""
    scope = telescope.Newtonian(750.0, 25.0, 150.0, vertex=100.0)
    small = 1e-3
    points, slope = scope.trace_exact(small, angle)
    assert np.isclose(abs(slope), 30 * np.tan(abs(angle)), rtol=1e-3, atol=1e-9)
    assert np.isclose(points[0][0], 100.0)
    assert np.isclose(points[1][0], 100.0 - 750.0 + scope.offset, atol=3)
    assert np.isclose(points[2][1], scope.offset + 25.0)
    if angle == 0:
        # a paraboloid has no spherical aberration
        slopes = [scope.trace_exact(y, 0)[1] for y in (-75.0, -40.0, 75.0)]
        assert np.allclose(slopes, 0)
        ends = [scope.trace_exact(y, 0)[0][2][0] for y in (-75.0, 75.0)]
        assert np.isclose(abs(ends[1] - ends[0]), scope.exit_pupil_diameter(), rtol=0.01)


def test_newtonian_diagonal():
    """The cone of light is narrower where it meets the diagonal."""
    scope = telescope.Newtonian(750.0, 25.0, 150.0, offset=100.0)
    assert np.isclose(scope.diagonal_width(), 20.0)
    assert np.isclose(scope.obstruction(), (20 / 150) ** 2)
    # rays from both edges of the field, at both edges of the mirror
    field = scope.field_of_view(20.0)
    assert np.isclose(np.tan(field / 2), 10 / 750)
    to_diagonal = 750.0 - 100.0
    heights = [y + (s * 10 - y) * to_diagonal / 750 for y in (-75, 75) for s in (-1, 1)]
    assert np.isclose(scope.diagonal_width(field), max(heights) - min(heights))


def test_newtonian_primary():
    """The spherical mirror has the same focal point in front of it."""
    primary = telescope.Newtonian(750.0, 25.0, 150.0).primary()
    assert np.isclose(primary.image_distance(-np.inf), -750.0)
    assert primary.D == 150.0


def test_drawings():
    """Blocked rays are gray, and the others leave the eyepiece."""
    for scope in (telescope.Galilean(200.0, -50.0, 30.0), telescope.Telescope(200.0, 20.0, 30.0)):
        plt.figure()
        scope.draw(angle=0.01)
        rays = [line for line in plt.gca().lines if line.get_color() == "blue"]
        assert len(rays) == 5
    plt.figure()
    telescope.Newtonian(750.0, 25.0, 150.0).draw(N=7)
    colors = [line.get_color() for line in plt.gca().lines]
    assert colors.count("blue") == 6
    assert colors.count("gray") == 1
    plt.close("all")


@pytest.mark.parametrize(
    "create, message",
    [
        (lambda: telescope.Telescope(-200.0, 20.0, 30.0), "objective must be positive"),
        (lambda: telescope.Telescope(200.0, 0.0, 30.0), "shorter"),
        (lambda: telescope.Galilean(200.0, -200.0, 30.0), "shorter"),
        (lambda: telescope.Telescope(200.0, 20.0, 0.0), "D must be positive"),
        (lambda: telescope.Telescope.from_length(0.5, 200.0, 30.0), "magnification"),
        (lambda: telescope.Galilean(200.0, 20.0, 30.0), "negative focal length"),
        (lambda: telescope.Newtonian(200.0, -20.0, 30.0), "positive focal length"),
        (lambda: telescope.Newtonian(200.0, 20.0, 30.0, offset=300.0), "offset"),
    ],
)
def test_impossible_telescopes(create, message):
    """Mistakes in the arguments raise an error."""
    with pytest.raises(ValueError, match=message):
        create()
