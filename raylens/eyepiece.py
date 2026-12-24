"""
Huygens and Ramsden eyepieces, which are made of two plano-convex lenses.

The field lens comes first and bends the light towards the eye lens, which is
next to the eye.  Both lenses are thin and made of the same glass.

- `Huygens`: the image being viewed is between the lenses.  The spacing is
  the average of the two focal lengths, which eliminates lateral color.
- `Ramsden`: the spacing is shorter, which leaves some lateral color but puts
  the image in front of the field lens, where a reticle can be placed.
- `Eyepiece`: any other pair of thin lenses.

Conventions:
    - Lengths are in mm, and angles are in radians.
    - Positions are relative to the field lens unless stated otherwise.
    - Fields of view are full angles, from one edge of the field to the other.

See Smith, Modern Optical Engineering, section 17.2, and Mahajan, Optical
Imaging and Aberrations, section 5.13.

Examples:
    Compare two eyepieces with the same focal length::

        from raylens import eyepiece

        for eye in (eyepiece.Huygens(25.0), eyepiece.Ramsden(25.0)):
            print(eye.f_field, eye.f_eye, eye.d)
            print(eye.EFL(), eye.eye_relief(), eye.field_stop(), eye.lateral_color())

    Draw the rays from the objective of a telescope to the eye::

        eyepiece.Ramsden(25.0).draw(z_pupil=-750.0, f_number=5.0)
"""

import matplotlib.pyplot as plt
import numpy as np

from raylens import thin, two_lenses

__all__ = ["Eyepiece", "Huygens", "Ramsden"]


def _focal_lengths(f, ratio, spacing):
    """
    Return the focal lengths of both lenses and the distance between them.

    Args:
        f: focal length of the eyepiece
        ratio: focal length of the field lens divided by that of the eye lens
        spacing: distance between the lenses divided by their average focal length
    """
    if f <= 0 or ratio <= 0:
        raise ValueError("The focal length and the ratio of the focal lengths must be positive")
    f_eye = f * (1 + ratio) * (1 - spacing / 2) / ratio
    f_field = ratio * f_eye
    return f_field, f_eye, spacing * (f_field + f_eye) / 2


class Eyepiece:
    """Two thin plano-convex lenses, with the flat side of the eye lens towards the eye."""

    # True when the flat side of the field lens faces the eye
    field_lens_flat_side_to_eye = True

    def __init__(self, f_field, f_eye, d, n_lens=1.5168, abbe=64.17):
        """
        Create an eyepiece.

        Args:
            f_field (float): Focal length of the field lens.
            f_eye (float): Focal length of the eye lens.
            d (float): Distance between the lenses.
            n_lens (float): Refractive index of both lenses.
            abbe (float): Abbe number of both lenses.
        """
        if f_field <= 0 or f_eye <= 0:
            raise ValueError("Both lenses must have positive focal lengths")
        if not 0 < d < f_field:
            raise ValueError(
                "The distance between the lenses must be positive and less than the focal length of the first"
            )
        self.f_field = f_field
        self.f_eye = f_eye
        self.d = d
        self.n_lens = n_lens
        self.abbe = abbe

    def EFL(self):
        """Return the effective focal length [mm]."""
        return two_lenses.EFL(self.f_field, self.f_eye, self.d)

    def FFL(self):
        """
        Return the position where the objective must form its image [mm].

        A positive value is behind the field lens, so the image is a virtual
        object that is never formed there.
        """
        return two_lenses.FFL(self.f_field, self.f_eye, self.d)

    def BFL(self):
        """Return the distance from the eye lens to the back focal point [mm]."""
        return two_lenses.BFL(self.f_field, self.f_eye, self.d)

    def magnifying_power(self):
        """Return the magnification compared with the bare eye at a distance of 250 mm [-]."""
        return 250 / self.EFL()

    def eye_relief(self, z_pupil=-np.inf):
        """
        Return the distance from the eye lens to the exit pupil [mm].

        Args:
            z_pupil:  position of the objective, negative in front of the field lens  [mm]
        """
        return two_lenses.image_distance(self.f_field, self.f_eye, self.d, z_pupil) - self.d

    def field_stop(self):
        """
        Return the position of the real image, where the field stop belongs [mm].

        It is negative in front of the field lens.  Otherwise it is between the
        lenses, where the image is viewed by the eye lens alone.
        """
        front = self.FFL()
        return front if front < 0 else self.d - self.f_eye

    def field_stop_diameter(self, field):
        """
        Return the diameter of the field stop [mm].

        Args:
            field:  full angle of the apparent field of view  [radians]
        """
        f = self.EFL() if self.FFL() < 0 else self.f_eye
        return 2 * f * np.tan(field / 2)

    def trace(self, y, u):
        """
        Trace a paraxial ray through both lenses.

        Args:
            y:  height of the ray at the field lens  [mm]
            u:  slope of the ray, positive upwards   [radians]

        Returns:
            height at the eye lens and slope behind it  [mm, radians]
        """
        u_inside = u - y / self.f_field
        y_eye = y + u_inside * self.d
        return y_eye, u_inside - y_eye / self.f_eye

    def lateral_color(self, z_pupil=-np.inf):
        """
        Return the relative difference in magnification between the F and C lines [-].

        The angle at which the eye sees a point in blue light is larger than
        that in red light by this fraction.

        Args:
            z_pupil:  position of the objective, negative in front of the field lens  [mm]
        """
        # chief ray with a height of 1 at the field lens
        u = -1 / z_pupil
        y_eye, u_final = self.trace(1, u)
        # both powers change by 1/abbe
        du_inside = -1 / self.f_field / self.abbe
        dy_eye = du_inside * self.d
        du_final = du_inside - dy_eye / self.f_eye - y_eye / self.f_eye / self.abbe
        return du_final / u_final

    def field_lens(self, D=None):
        """
        Return the field lens as a `thin.Lens` at the origin.

        Args:
            D (float | None): Diameter of the lens.
        """
        R = (self.n_lens - 1) * self.f_field
        radii = (R, np.inf) if self.field_lens_flat_side_to_eye else (np.inf, -R)
        return thin.Lens(self.n_lens, *radii, D=D, abbe=self.abbe)

    def eye_lens(self, D=None):
        """
        Return the eye lens as a `thin.Lens` behind the field lens.

        Args:
            D (float | None): Diameter of the lens.
        """
        R = (self.n_lens - 1) * self.f_eye
        return thin.Lens(self.n_lens, R, np.inf, vertex=self.d, D=D, abbe=self.abbe)

    def draw(self, field=0.5, z_pupil=None, f_number=8):
        """
        Draw the eyepiece, and the light from three points of the image.

        The shapes of the lenses are to scale, but the rays bend as if the
        lenses were thin.

        Args:
            field (float): Full angle of the apparent field of view [radians].
            z_pupil (float | None): Position of the objective, 20 focal
                lengths in front of the field lens when None.
            f_number (float): Focal length of the objective divided by its diameter.
        """
        f = self.EFL()
        front = self.FFL()
        z_pupil = -20 * f if z_pupil is None else z_pupil
        z_start = min(front, 0) - f / 3
        relief = self.eye_relief(z_pupil)
        z_end = self.d + 1.5 * relief

        heights = np.zeros((2, 0))
        for point, color in ((1, "r"), (0, "g"), (-1, "b")):
            y_image = point * f * np.tan(field / 2)
            chief = y_image / (front - z_pupil)
            for slope in (chief - 0.5 / f_number, chief, chief + 0.5 / f_number):
                y = y_image - slope * front
                y_eye, u = self.trace(y, slope)
                z = [z_start, 0, self.d, z_end]
                plt.plot(z, [y + slope * z_start, y, y_eye, y_eye + u * (z_end - self.d)], color, lw=1)
                heights = np.append(heights, [[abs(y)], [abs(y_eye)]], axis=1)

        for make, f_lens, y in ((self.field_lens, self.f_field, heights[0]), (self.eye_lens, self.f_eye, heights[1])):
            D = min(2.4 * y.max(), 1.8 * (self.n_lens - 1) * f_lens)
            plt.fill(*make(D).polygon().T, facecolor="blue", edgecolor="blue", alpha=0.2)

        # the field stop has a hole for the image
        inner, z_stop = self.field_stop_diameter(field) / 2, self.field_stop()
        for sign in (-1, 1):
            plt.plot([z_stop, z_stop], [sign * inner, sign * (inner + f / 5)], "k", lw=3)
        plt.plot([self.d + relief], [0], "k|", markersize=20)
        plt.axhline(0, color="k", lw=0.5)
        plt.gca().set_aspect("equal")
        plt.xlabel("z (mm)")
        plt.ylabel("y (mm)")


class Huygens(Eyepiece):
    """
    Huygens (or Huygenian) eyepiece, with the image between its lenses.

    The curved sides of both lenses face the objective.  It has no lateral
    color for a distant objective.
    """

    def __init__(self, f, ratio=2, n_lens=1.5168, abbe=64.17):
        """
        Create a Huygens eyepiece with a given focal length.

        Args:
            f (float): Focal length of the eyepiece.
            ratio (float): Focal length of the field lens divided by that of the
                eye lens, which is greater than 1.
            n_lens (float): Refractive index of both lenses.
            abbe (float): Abbe number of both lenses.
        """
        if ratio <= 1:
            raise ValueError("The field lens of a Huygens eyepiece has a longer focal length than the eye lens")
        super().__init__(*_focal_lengths(f, ratio, 1), n_lens=n_lens, abbe=abbe)


class Ramsden(Eyepiece):
    """
    Ramsden eyepiece, with the image in front of its field lens.

    The curved sides of the lenses face each other.
    """

    field_lens_flat_side_to_eye = False

    def __init__(self, f, ratio=1, spacing=0.7, n_lens=1.5168, abbe=64.17):
        """
        Create a Ramsden eyepiece with a given focal length.

        Args:
            f (float): Focal length of the eyepiece.
            ratio (float): Focal length of the field lens divided by that of the
                eye lens.
            spacing (float): Distance between the lenses divided by the average
                of their focal lengths.  Lateral color is smaller when this is
                closer to 1, but then the image is closer to the field lens.
            n_lens (float): Refractive index of both lenses.
            abbe (float): Abbe number of both lenses.
        """
        if not 0 < spacing * (1 + ratio) / 2 < 1:
            raise ValueError(
                "The image of a Ramsden eyepiece must be in front of the field lens, so reduce the spacing"
            )
        super().__init__(*_focal_lengths(f, ratio, spacing), n_lens=n_lens, abbe=abbe)
