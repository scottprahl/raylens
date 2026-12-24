"""
Projectors, which form a large image of a slide or a film on a screen.

A `Projector` has a lamp, a condenser, a slide, and a projection lens.  The
projection lens forms the image of the slide on the screen.  The condenser
forms the image of the lamp in the projection lens, and not on the slide, so
that the filament cannot be seen on the screen.  This is Koehler illumination.
It gives every point of the slide light that fills the entire projection lens.

Conventions:
    - Lengths are in mm, except that illuminance is per square meter.
    - Positions are relative to the slide, and light travels towards +z.
    - The magnification is negative because the image is inverted.  This is
      why slides are put in upside down.
    - All lenses are thin.

See Smith, Modern Optical Engineering, sections 12.10 and 17.4, and O'Shea,
Elements of Modern Optical Design, section 11.5.

Examples:
    Design a slide projector for a screen that is 2.65 m wide and 7.76 m away::

        from raylens import projector

        p = projector.Projector.for_screen(2650, 7760, slide=(34, 22), D=24.4, source=9.9)
        print(p.f_lens, p.screen_size(), p.f_number())

    Find the condenser, and how bright the screen is::

        print(p.condenser_focal_length(), p.condenser_diameter())
        print(p.illuminance(luminance=30, transmission=0.6))
        p.draw()
"""

import matplotlib.pyplot as plt
import numpy as np

from raylens import thin

__all__ = ["Projector"]


class Projector:
    """Projector with a condenser that forms an image of the lamp in the projection lens."""

    def __init__(self, f_lens, distance, D, source, slide=(36, 24), gap=5):
        """
        Create a projector.

        Args:
            f_lens (float): Focal length of the projection lens.
            distance (float): Distance from the projection lens to the screen.
            D (float): Diameter of the projection lens.
            source (float): Diameter of the light source.
            slide (tuple): Width and height of the slide.
            gap (float): Distance from the condenser to the slide.
        """
        if min(f_lens, D, source, *slide) <= 0:
            raise ValueError("The focal length, the lens, the source, and the slide must be positive")
        if distance <= f_lens:
            raise ValueError("The screen must be farther from the lens than its focal length")
        if gap < 0:
            raise ValueError("The condenser must be in front of the slide")
        self.f_lens = f_lens
        self.distance = distance
        self.D = D
        self.source = source
        self.slide = tuple(slide)
        self.gap = gap
        if self._sine() >= 1:
            raise ValueError("No condenser can fill the projection lens, because the light source is too small")

    @classmethod
    def for_screen(cls, width, distance, D, source, slide=(36, 24), gap=5):
        """
        Create a projector that fills the width of a screen.

        Args:
            width (float): Width of the screen.
            distance (float): Distance from the projection lens to the screen.
            D (float): Diameter of the projection lens.
            source (float): Diameter of the light source.
            slide (tuple): Width and height of the slide.
            gap (float): Distance from the condenser to the slide.
        """
        if min(width, distance, slide[0]) <= 0:
            raise ValueError("The width of the screen and of the slide, and the distance, must be positive")
        return cls(distance / (1 + width / slide[0]), distance, D, source, slide=slide, gap=gap)

    def lens_position(self):
        """Return the distance from the slide to the projection lens [mm]."""
        return 1 / (1 / self.f_lens - 1 / self.distance)

    def magnification(self):
        """Return the transverse magnification of the slide, which is negative [-]."""
        return -self.distance / self.lens_position()

    def screen_size(self):
        """Return the width and the height of the image on the screen [mm]."""
        width, height = self.slide
        return -self.magnification() * width, -self.magnification() * height

    def f_number(self):
        """Return the f-number of the projection lens [-]."""
        return self.f_lens / self.D

    def field_of_view(self):
        """Return the full angle between opposite corners of the image, seen from the lens [radians]."""
        return 2 * np.arctan(np.hypot(*self.slide) / 2 / self.lens_position())

    def condenser_magnification(self):
        """Return the magnification of the light source that fills the projection lens [-]."""
        return -self.D / self.source

    def source_position(self):
        """Return the position of the light source, which is negative [mm]."""
        return -self.gap + (self.gap + self.lens_position()) / self.condenser_magnification()

    def condenser_focal_length(self):
        """Return the focal length of the condenser [mm]."""
        return 1 / (1 / (self.gap + self.lens_position()) - 1 / (self.source_position() + self.gap))

    def condenser_diameter(self):
        """
        Return the smallest diameter of the condenser that lights the corners of the slide evenly [mm].

        The ray that needs the largest condenser goes through the corner of
        the slide to the opposite edge of the projection lens.
        """
        corner = np.hypot(*self.slide) / 2
        return 2 * corner + (2 * corner + self.D) * self.gap / self.lens_position()

    def _sine(self):
        """Return the sine of the collection angle, which would be more than one if the source is too small."""
        return np.hypot(*self.slide) / 2 / self.lens_position() * self.D / self.source

    def collection_angle(self):
        """
        Return the half angle of the light that is collected from the source [radians].

        This is the light that goes to the corners of the slide.  The sine
        condition gives a larger angle than the drawing, which has thin lenses.
        See Smith, equation 12.24.
        """
        return np.arcsin(self._sine())

    def illuminance(self, luminance, transmission=1, angle=0):
        """
        Return the illuminance of the screen without a slide [lux].

        The illuminance decreases with the fourth power of the cosine of the
        angle to the axis.

        Args:
            luminance:     luminance of the source                   [cd/mm**2]
            transmission:  fraction of the light that is not lost    [-]
            angle:         angle between the point on the screen and
                           the axis, seen from the projection lens   [radians]
        """
        sine = np.sin(np.arctan(self.D / 2 / self.distance))
        return 1e6 * transmission * np.pi * luminance * sine**2 * np.cos(angle) ** 4

    def luminous_flux(self, luminance, transmission=1):
        """
        Return the light that reaches the screen without a slide [lumens].

        This does not include the lower illuminance at the edges.

        Args:
            luminance:     luminance of the source                   [cd/mm**2]
            transmission:  fraction of the light that is not lost    [-]
        """
        width, height = self.screen_size()
        return self.illuminance(luminance, transmission) * width * height / 1e6

    def draw(self):
        """
        Draw the projector, and light from the lamp that goes towards the screen.

        The colors show light that goes through the top, the center, and the
        bottom of the slide.  The light of each color fills the projection
        lens, and goes to one point on the screen.
        """
        z_source, z_condenser, z_lens = self.source_position(), -self.gap, self.lens_position()
        # the screen is too far away to be drawn
        z_end = min(1.6 * z_lens, z_lens + self.distance)
        corner = np.hypot(*self.slide) / 2

        for y_slide, color in ((corner, "r"), (0, "g"), (-corner, "b")):
            for y_lens in (-self.D / 2, 0, self.D / 2):
                y_source = y_lens / self.condenser_magnification()
                y_condenser = y_slide - (y_lens - y_slide) * self.gap / z_lens
                y_screen = self.magnification() * y_slide
                y_end = y_lens + (y_screen - y_lens) * (z_end - z_lens) / self.distance
                z = [z_source, z_condenser, 0, z_lens, z_end]
                plt.plot(z, [y_source, y_condenser, y_slide, y_lens, y_end], color, lw=1)

        axis = plt.gca()
        for z, D, name in ((z_condenser, self.condenser_diameter(), "condenser"), (z_lens, self.D, "projection lens")):
            # the focal length only selects the symbol of a converging lens
            thin.Simple(1000 * D, vertex=z, D=D).draw(axis)
            plt.text(z, 0.65 * D, name, ha="right" if z < 0 else "center", va="bottom")
        plt.plot([z_source, z_source], [-self.source / 2, self.source / 2], "orange", lw=5)
        plt.text(z_source, 0.8 * self.source, "lamp", ha="center", va="bottom")
        plt.plot([0, 0], [-corner, corner], "k", lw=2)
        plt.text(0, 0.6 * self.condenser_diameter(), " slide", ha="left", va="bottom")

        plt.axhline(0, color="k", lw=0.5)
        axis.set_aspect("equal")
        plt.ylim(-0.8 * self.condenser_diameter(), 0.8 * self.condenser_diameter())
        plt.xlabel("z (mm)")
        plt.ylabel("y (mm)")
        plt.title("Magnification %.0f" % self.magnification())
