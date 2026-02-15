"""
Paraxial models for spherical mirrors.

This module provides mirror-specific wrappers built on
`raylens.surface.Spherical`. A spherical mirror is represented by the same
first-order equations used for spherical refracting surfaces, with reflection
modeled by an effective index change from `n_env` to `-n_env`.

The main class, `Spherical`, inherits the paraxial analysis methods from
`raylens.surface.Spherical`, including power, focal locations, image distance,
magnification, and paraxial ray refraction helpers.

Conventions:
    - `z` is the optical-axis coordinate.
    - `y` is height above the axis.
    - `R` and axial distances follow the same sign conventions as
      `raylens.surface.Spherical`.
    - Use one consistent length unit (for example, all mm).

Examples:
    Compute mirror imaging properties::

        from raylens import mirror

        m = mirror.Spherical(R=-160.0, n_env=1.0, vertex=0.0)
        print(f"EFL: {m.EFL():.1f}")
        print(f"Image distance for z_object=-300: {m.image_distance(-300.0):.1f}")

    Draw principal paraxial rays through a mirror layout::

        import matplotlib.pyplot as plt
        from raylens import mirror, layout

        m = mirror.Spherical(R=300.0, vertex=0.0)
        system = layout.Spherical(m)
        system.draw_system(z_start=-400.0, y_start=20.0, z_final=350.0, rays=True)
        m.draw()
        plt.show()
"""

import numpy as np
import matplotlib.pyplot as plt

from raylens import surface


class Spherical(surface.Spherical):
    """
    A class to help to ray-trace spherical surfaces.

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    def __init__(self, R, n_env=1, vertex=0, D=None, auto_half_angle_deg=15.0):
        """
        Initialize a mirror object.

        Args:
            R (float): Radius of the spherical mirror.
            n_env (float): Refractive index of the surrounding medium.
            vertex (float): Vertex location of the mirror surface.
            D (float | None): Optional clear-aperture diameter. When None, a
                default angular span is used to pick an automatic diameter for
                drawing and marginal-ray launch.
            auto_half_angle_deg (float): Half-angle used for the automatic
                diameter when ``D`` is not provided.
        """
        surface.Spherical.__init__(self, n_env, -n_env, R, vertex=vertex)
        self.is_mirror = True
        self.D = D
        self.auto_half_angle_deg = auto_half_angle_deg

        if self.auto_half_angle_deg <= 0 or self.auto_half_angle_deg >= 90:
            raise ValueError("auto_half_angle_deg must be between 0 and 90 degrees")

        if self.D is not None:
            if self.D <= 0:
                raise ValueError("D must be positive")
            if self.D / 2 >= abs(self.R):
                raise ValueError("D must be smaller than 2*abs(R)")

    def semi_diameter(self):
        """Return mirror semi-diameter used for drawing/layout rays."""
        if self.D is not None:
            return abs(self.D) / 2
        theta = np.radians(self.auto_half_angle_deg)
        return abs(self.R) * np.sin(theta)

    def draw(self):
        """Draw representation in the zy-plane using explicit or auto diameter."""
        theta_max = np.arcsin(self.semi_diameter() / abs(self.R))
        theta = np.linspace(-theta_max, theta_max, 50)
        if self.R > 0:
            theta += np.pi
        y = abs(self.R) * np.sin(theta)
        z = abs(self.R) * np.cos(theta) + self.vertex + self.R
        plt.plot(z, y, "k")

    def __str__(self):
        """Describe self."""
        a = "vertex = %.3f" % (self.vertex)
        b = ", radius = %.3f" % self.R
        c = ", center = %.3f" % (self.vertex + self.R)
        return a + b + c
