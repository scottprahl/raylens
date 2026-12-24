"""
Compound microscopes, in which an eyepiece magnifies the image formed by an objective.

- `Microscope`: the objective forms the image itself, usually 160 mm behind
  its focal point.
- `InfinityCorrected`: the light is parallel behind the objective, and a tube
  lens forms the image.  Most modern microscopes work this way, because filters
  and beam splitters can be added between the two without moving the image.

Conventions:
    - Lengths are in mm.
    - Positions are relative to the objective.
    - The magnification is negative because the image is inverted.
    - All lenses are thin.
    - The aperture stop is at the back focal point of the objective, as in
      most objectives, so the chief rays are parallel to the axis at the object.

See Smith, Modern Optical Engineering, section 13.5.

Examples:
    Find the properties of a 40x/0.65 objective with a 10x eyepiece::

        from raylens import microscope

        scope = microscope.Microscope.from_powers(objective=40, eyepiece=10, NA=0.65)
        print(scope.magnification(), scope.resolution(), scope.useful_magnification())
        print(scope.field_of_view(18.0), scope.exit_pupil_diameter())

    Use the same objective power with a tube lens::

        scope = microscope.InfinityCorrected.from_powers(objective=40, eyepiece=10, NA=0.65, f_tube=200.0)
        print(scope.f_objective, scope.length())
        scope.draw()
"""

import matplotlib.pyplot as plt
import numpy as np

from raylens import thin

__all__ = ["Microscope", "InfinityCorrected"]

# distance of the most comfortable view without a microscope [mm]
NEAR_POINT = 250


class Microscope:
    """Microscope with an objective that forms the image itself."""

    def __init__(self, f_objective, f_eyepiece, NA, tube_length=160, n_object=1):
        """
        Create a microscope.

        Args:
            f_objective (float): Focal length of the objective.
            f_eyepiece (float): Focal length of the eyepiece.
            NA (float): Numerical aperture of the objective.
            tube_length (float): Distance from the back focal point of the
                objective to the image, which is at the front focal point of
                the eyepiece.
            n_object (float): Refractive index between the object and the
                objective, such as 1.515 for immersion oil.
        """
        if min(f_objective, f_eyepiece, tube_length) <= 0:
            raise ValueError("The focal lengths and the length of the tube must be positive")
        if not 0 < NA < n_object:
            raise ValueError("The numerical aperture must be positive and less than the index around the object")
        self.f_objective = f_objective
        self.f_eyepiece = f_eyepiece
        self.NA = NA
        self.tube_length = tube_length
        self.n_object = n_object

    @classmethod
    def from_powers(cls, objective, eyepiece, NA, **kwargs):
        """
        Create a microscope from the numbers engraved on its parts.

        The magnification of the objective is for the given length of the
        tube, or for the given focal length of the tube lens.

        Args:
            objective (float): Magnification of the objective, such as 40.
            eyepiece (float): Magnification of the eyepiece, such as 10.
            NA (float): Numerical aperture of the objective.
            **kwargs: Other arguments of the microscope.
        """
        if min(objective, eyepiece) <= 0:
            raise ValueError("The magnifications of the objective and the eyepiece must be positive")
        scope = cls(1, NEAR_POINT / eyepiece, NA, **kwargs)
        scope.f_objective = scope.tube_length / objective
        return scope

    def objective_magnification(self):
        """Return the transverse magnification of the image in front of the eyepiece [-]."""
        return -self.tube_length / self.f_objective

    def eyepiece_magnification(self):
        """Return the magnification of the eyepiece compared with the bare eye at 250 mm [-]."""
        return NEAR_POINT / self.f_eyepiece

    def magnification(self):
        """Return the total magnification compared with the bare eye at 250 mm [-]."""
        return self.objective_magnification() * self.eyepiece_magnification()

    def EFL(self):
        """Return the effective focal length of the entire microscope [mm]."""
        return NEAR_POINT / self.magnification()

    def object_distance(self):
        """Return the position of the object, which is negative [mm]."""
        return -self.n_object * (self.f_objective + self.f_objective**2 / self.tube_length)

    def lenses(self):
        """Return the focal length and the position of each lens [mm]."""
        image = self.f_objective + self.tube_length
        return [(self.f_objective, 0), (self.f_eyepiece, image + self.f_eyepiece)]

    def length(self):
        """Return the distance from the objective to the eyepiece [mm]."""
        return self.lenses()[-1][1]

    def image_position(self):
        """Return the position of the image that is viewed with the eyepiece [mm]."""
        return self.length() - self.f_eyepiece

    def trace(self, y_object, aperture):
        """
        Trace a paraxial ray from the object through all lenses.

        Args:
            y_object:  height of the ray at the object  [mm]
            aperture:  sine of the angle of the ray multiplied by the index
                       around the object, between -NA and NA  [-]

        Returns:
            heights at each lens and slope behind the last one  [mm, radians]
        """
        y, u, z = y_object, aperture, self.object_distance() / self.n_object
        heights = []
        for f, z_lens in self.lenses():
            y = y + u * (z_lens - z)
            u = u - y / f
            z = z_lens
            heights.append(y)
        return heights, u

    def eye_relief(self):
        """Return the distance from the eyepiece to the exit pupil [mm]."""
        heights, u = self.trace(1, 0)
        return -heights[-1] / u

    def exit_pupil_diameter(self):
        """Return the diameter of the beam that enters the eye [mm]."""
        return 2 * self.NA * abs(self.EFL())

    def resolution(self, wavelength=0.00055):
        """
        Return the smallest distance between two points that can be resolved [mm].

        This is the Rayleigh criterion for incoherent light.

        Args:
            wavelength:  wavelength in vacuum  [mm]
        """
        return 0.61 * wavelength / self.NA

    def useful_magnification(self, wavelength=0.00055):
        """
        Return the magnification for which the eye just sees all of the detail [-].

        The eye is assumed to resolve 1 arcminute.  Two to four times more
        is comfortable, but does not show any more detail.

        Args:
            wavelength:  wavelength in vacuum  [mm]
        """
        return NEAR_POINT * np.radians(1 / 60) / self.resolution(wavelength)

    def field_of_view(self, field_number=18):
        """
        Return the diameter of the part of the object that can be seen [mm].

        Args:
            field_number:  diameter of the field stop of the eyepiece  [mm]
        """
        return field_number / abs(self.objective_magnification())

    def draw(self, field_number=18):
        """
        Draw the lenses, and the light from three points of the object.

        Heights and lengths have different scales.

        Args:
            field_number (float): Diameter of the field stop of the eyepiece [mm].
        """
        z_lenses = [z for _, z in self.lenses()]
        relief = self.eye_relief()
        z_end = z_lenses[-1] + 1.5 * relief
        largest = np.zeros(len(z_lenses))
        for point, color in ((1, "r"), (0, "g"), (-1, "b")):
            y_object = point * self.field_of_view(field_number) / 2
            for aperture in (-self.NA, 0, self.NA):
                heights, u = self.trace(y_object, aperture)
                largest = np.maximum(largest, np.abs(heights))
                y_end = heights[-1] + u * (z_end - z_lenses[-1])
                plt.plot([self.object_distance(), *z_lenses, z_end], [y_object, *heights, y_end], color, lw=1)

        for (f, z), y in zip(self.lenses(), largest):
            thin.Simple(f, vertex=z, D=min(2.4 * y, 1.9 * f)).draw(plt.gca())

        z_stop, inner = self.image_position(), field_number / 2
        for sign in (-1, 1):
            plt.plot([z_stop, z_stop], [sign * inner, sign * 1.5 * inner], "k", lw=3)
        plt.plot([z_lenses[-1] + relief], [0], "k|", markersize=20)
        plt.axhline(0, color="k", lw=0.5)
        plt.xlabel("z (mm)")
        plt.ylabel("y (mm)")
        plt.title("Magnification %.0f" % self.magnification())


class InfinityCorrected(Microscope):
    """Microscope with an objective that makes the light parallel, and a tube lens that forms the image."""

    def __init__(self, f_objective, f_eyepiece, NA, f_tube=200, space=100, n_object=1):
        """
        Create an infinity-corrected microscope.

        Args:
            f_objective (float): Focal length of the objective.
            f_eyepiece (float): Focal length of the eyepiece.
            NA (float): Numerical aperture of the objective.
            f_tube (float): Focal length of the tube lens.  It depends on the
                manufacturer, and is usually between 160 and 200 mm.
            space (float): Distance from the objective to the tube lens.
            n_object (float): Refractive index between the object and the objective.
        """
        if space <= 0:
            raise ValueError("The distance between the objective and the tube lens must be positive")
        super().__init__(f_objective, f_eyepiece, NA, tube_length=f_tube, n_object=n_object)
        self.space = space

    def object_distance(self):
        """Return the position of the object, which is at the focal point of the objective [mm]."""
        return -self.n_object * self.f_objective

    def lenses(self):
        """Return the focal length and the position of each lens [mm]."""
        f_tube = self.tube_length
        return [(self.f_objective, 0), (f_tube, self.space), (self.f_eyepiece, self.space + f_tube + self.f_eyepiece)]
