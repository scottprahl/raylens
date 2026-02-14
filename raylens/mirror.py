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

from raylens import surface


class Spherical(surface.Spherical):
    """
    A class to help to ray-trace spherical surfaces.

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    def __init__(self, R, n_env=1, vertex=0):
        """
        Initialize a mirror object.

        Args:
            R (float): Radius of the spherical mirror.
            n_env (float): Refractive index of the surrounding medium.
            vertex (float): Vertex location of the mirror surface.
        """
        surface.Spherical.__init__(self, n_env, -n_env, R, vertex=vertex)

    def __str__(self):
        """Describe self."""
        a = "vertex = %.3f" % (self.vertex)
        b = ", radius = %.3f" % self.R
        c = ", center = %.3f" % (self.vertex + self.R)
        return a + b + c
