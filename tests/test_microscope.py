"""Tests of compound microscopes."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from raylens import microscope, two_lenses

INCH = 25.4
SCOPES = [
    microscope.Microscope.from_powers(10, 10, 0.25),
    microscope.Microscope.from_powers(100, 10, 1.25, n_object=1.515),
    microscope.InfinityCorrected.from_powers(10, 10, 0.25),
    microscope.InfinityCorrected.from_powers(100, 10, 1.25, f_tube=180, space=60, n_object=1.515),
]


def test_smith_exercise():
    """Two lenses of 2 inches, with the object 3 inches away: chapter 13, exercise 3."""
    # the image is 6 inches behind the objective
    scope = microscope.Microscope(2 * INCH, 2 * INCH, 0.1, tube_length=4 * INCH)
    assert np.isclose(scope.object_distance(), -3 * INCH)
    assert np.isclose(scope.image_position(), 6 * INCH)
    assert np.isclose(scope.length(), 8 * INCH)
    assert np.isclose(scope.objective_magnification(), -2)
    # Smith uses 10 inches instead of 250 mm
    assert np.isclose(scope.magnification(), -10, rtol=0.02)


def test_smith_125_power_microscope():
    """Section 14.9 has a microscope with a length of 200 mm and a working distance of 20 mm."""
    f_objective, f_eyepiece = 18.018, 18.182
    scope = microscope.Microscope(f_objective, f_eyepiece, 0.1, tube_length=200 - f_objective - f_eyepiece)
    assert np.isclose(scope.magnification(), -125, rtol=1e-3)
    assert np.isclose(scope.EFL(), -2, rtol=1e-3)
    assert np.isclose(scope.object_distance(), -20, rtol=1e-3)


def test_common_objectives():
    """A 16 mm objective has a magnification of 10."""
    scope = SCOPES[0]
    assert np.isclose(scope.f_objective, 16)
    assert np.isclose(scope.f_eyepiece, 25)
    assert np.isclose(scope.magnification(), -100)
    assert np.isclose(scope.field_of_view(18), 1.8)
    assert np.isclose(scope.EFL(), two_lenses.EFL(16, 25, scope.length()))
    # magnification beyond 225 NA is empty
    assert np.isclose(scope.useful_magnification(), 225 * 0.25, rtol=0.05)
    assert np.isclose(scope.resolution(), 0.00134, rtol=0.01)
    assert np.isclose(scope.resolution(0.0004) / scope.resolution(0.0008), 0.5)

    modern = SCOPES[2]
    assert np.isclose(modern.f_objective, 20)
    assert np.isclose(modern.object_distance(), -20)
    assert np.isclose(modern.length(), 100 + 200 + 25)


@pytest.mark.parametrize("scope", SCOPES)
def test_rays(scope):
    """Rays from one point leave the eyepiece parallel, at an angle that is magnified."""
    y_object = 0.05
    aperture = np.array([-scope.NA, 0, scope.NA])
    heights, u = scope.trace(y_object, aperture)
    assert np.allclose(np.abs(u), abs(scope.magnification()) * y_object / microscope.NEAR_POINT)
    assert np.isclose(heights[-1][2] - heights[-1][0], scope.exit_pupil_diameter()) or np.isclose(
        heights[-1][0] - heights[-1][2], scope.exit_pupil_diameter()
    )

    # the image in front of the eyepiece
    y_before = heights[-1] - (u + heights[-1] / scope.f_eyepiece) * scope.f_eyepiece
    assert np.allclose(y_before, scope.objective_magnification() * y_object)

    # the beams from all points cross at the exit pupil
    pupil = heights[-1] + u * scope.eye_relief()
    center, slope = scope.trace(0, aperture)
    assert np.allclose(pupil, center[-1] + slope * scope.eye_relief())
    assert np.isclose(pupil[1], 0)


def test_space_does_not_change_the_image():
    """The tube lens can be moved, because the light in front of it is parallel."""
    near, far = [microscope.InfinityCorrected.from_powers(20, 10, 0.4, space=s) for s in (50, 150)]
    assert np.isclose(near.trace(0.1, 0.2)[1], far.trace(0.1, 0.2)[1])
    assert np.isclose(far.length() - near.length(), 100)
    # only the exit pupil moves
    assert far.eye_relief() < near.eye_relief()


@pytest.mark.parametrize("scope", SCOPES)
def test_drawing(scope):
    """There are nine rays."""
    plt.figure()
    scope.draw()
    count = len(scope.lenses()) + 2
    assert len([line for line in plt.gca().lines if len(line.get_xdata()) == count]) == 9
    plt.close("all")


@pytest.mark.parametrize(
    "create, message",
    [
        (lambda: microscope.Microscope(-16, 25, 0.25), "must be positive"),
        (lambda: microscope.Microscope(16, 25, 1.25), "numerical aperture"),
        (lambda: microscope.Microscope.from_powers(10, 0, 0.25), "magnifications"),
        (lambda: microscope.InfinityCorrected.from_powers(0, 10, 0.25), "magnifications"),
        (lambda: microscope.InfinityCorrected(20, 25, 0.25, space=0), "tube lens"),
    ],
)
def test_impossible_microscopes(create, message):
    """Mistakes in the arguments raise an error."""
    with pytest.raises(ValueError, match=message):
        create()
