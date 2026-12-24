"""
Spherical, parabolic, and other conic mirrors.

This module provides mirror-specific wrappers built on
`raylens.surface.Spherical`. A spherical mirror is represented by the same
first-order equations used for spherical refracting surfaces, with reflection
modeled by an effective index change from `n_env` to `-n_env`.

- `Spherical` inherits the paraxial analysis methods from
  `raylens.surface.Spherical`, including power, focal locations, image
  distance, magnification, and paraxial ray refraction helpers.
- `Conic` is an ellipsoid, a paraboloid, or a hyperboloid.
- `Parabolic` is a paraboloid with a given focal length.

All mirrors have the same methods for third-order aberrations as lenses, such
as `aberrations()`, `blurs()`, `aberrations_with_stop()`, and `natural_stop()`.
They have no chromatic aberration.  `reflect_exact()` reflects exact rays.

See Smith, Modern Optical Engineering, sections 18.2 to 18.4.

Conventions:
    - `z` is the optical-axis coordinate.
    - `y` is height above the axis.
    - `R` and axial distances follow the same sign conventions as
      `raylens.surface.Spherical`.
    - A concave mirror has a negative `R` for light that travels towards +z.
    - `h_lens` is the height of the ray at the mirror, and `H` is the height
      of the image.
    - Stops are in the light in front of the mirror, so `z_stop` is negative.
    - Lengths are in mm, and powers are in diopters.

Examples:
    Compute mirror imaging properties::

        from raylens import mirror

        m = mirror.Spherical(R=-160.0, n_env=1.0, vertex=0.0)
        print(f"EFL: {m.EFL():.1f}")
        print(f"Image distance for z_object=-300: {m.image_distance(-300.0):.1f}")

    Compare the blurs of a spherical and a parabolic mirror for a star that is
    0.5 degrees off axis::

        import numpy as np
        from raylens import mirror

        H = 1000 * np.radians(0.5)
        for m in (mirror.Spherical(R=-2000), mirror.Parabolic(f=1000)):
            print(m.blurs(-np.inf, 100, H))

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
from raylens._paraxial_math import divide
from raylens._third_order import ThirdOrder

__all__ = ["Spherical", "Conic", "Parabolic"]


class Spherical(ThirdOrder, surface.Spherical):
    """
    A class to help to ray-trace spherical surfaces.

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    # conic constant
    K = 0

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
        self.n_after = -n_env
        self.D = D
        self.auto_half_angle_deg = auto_half_angle_deg

        if self.auto_half_angle_deg <= 0 or self.auto_half_angle_deg >= 90:
            raise ValueError("auto_half_angle_deg must be between 0 and 90 degrees")

        if self.D is not None:
            if self.D <= 0:
                raise ValueError("D must be positive")
            if self.K > -1 and self.D / 2 >= abs(self.R) / np.sqrt(1 + self.K):
                raise ValueError("D must be smaller than 2*abs(R)/sqrt(1+K)")

    def semi_diameter(self):
        """Return mirror semi-diameter used for drawing/layout rays."""
        if self.D is not None:
            return abs(self.D) / 2
        theta = np.radians(self.auto_half_angle_deg)
        return abs(self.R) * np.sin(theta)

    def sag(self, r):
        """
        Return the position of the surface relative to the vertex [mm].

        Args:
            r:  distance from the axis  [mm]
        """
        return r**2 / self.R / (1 + np.sqrt(1 - (1 + self.K) * (r / self.R) ** 2))

    def draw(self):
        """Draw representation in the zy-plane using explicit or auto diameter."""
        y = np.linspace(-self.semi_diameter(), self.semi_diameter(), 50)
        plt.plot(self.vertex + self.sag(y), y, "k")

    def __str__(self):
        """Describe self."""
        a = "vertex = %.3f" % (self.vertex)
        b = ", radius = %.3f" % self.R
        c = ", center = %.3f" % (self.vertex + self.R)
        return a + b + c

    def _rays(self, z_object):
        """
        Trace an axial and a chief ray.

        The axial ray has a height of 1 at the mirror.  The chief ray hits the
        vertex of the mirror and has a height of 1 in the image.

        Args:
            z_object:  object distance from vertex           [mm]

        Returns:
            y_axial, u_axial, y_chief, u_chief
            with heights at the mirror, and slopes in front of and behind it
        """
        if np.ndim(z_object) == 0 and z_object == 0:
            raise ValueError("Aberrations need an axial ray with a height at the mirror, so z_object cannot be 0")
        zero, one = np.zeros(np.shape(z_object)), np.ones(np.shape(z_object))
        slope = -1 / self._finite_image(z_object)
        u_axial = -1 / z_object
        return (
            np.array([one]),
            np.array([u_axial, self.refract(1, u_axial)]),
            np.array([zero]),
            np.array([slope, -slope]),
        )

    def _unit_aberrations(self, z_object):
        """Return the aberrations for h_lens=1 and H=1."""
        y_a, u_a, y_c, u_c = self._rays(z_object)
        return self.surface_aberrations(y_a[0], u_a[0], y_c[0], u_c[0])

    def surface_aberrations(self, y_axial, u_axial, y_chief, u_chief):
        """
        Return the contribution of this mirror to a system of several surfaces.

        As for `raylens.surface.Spherical.aberrations`, the sum over all
        surfaces must be multiplied by the height of the final image.

        Args:
            y_axial:  axial ray height at the mirror         [mm]
            u_axial:  axial ray angle in front of the mirror [radians]
            y_chief:  chief ray height at the mirror         [mm]
            u_chief:  chief ray angle in front of the mirror [radians]

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [-]
        """
        total = surface.Spherical.aberrations(self, y_axial, u_axial, y_chief, u_chief)
        # a conic differs from a sphere by K*r**4/(8*R**3)
        invariant = self.n_i * (y_chief * u_axial - y_axial * u_chief)
        conic = self.K * (self.n_t - self.n_i) / self.R**3 / (2 * invariant)
        zero = 0 * total[0]
        powers = [y_axial**4, y_axial**3 * y_chief, y_axial**2 * y_chief**2, zero, y_axial * y_chief**3]
        return total + conic * np.array(powers)

    def _exact_fan(self, y, slope, z_plane):
        """Return the heights and slopes in a plane of exact rays that start in the plane of the vertex."""
        zero, one = np.zeros_like(y), np.ones_like(y)
        p, d = self.reflect_exact(
            np.stack([zero, y, self.vertex * one], axis=-1), np.stack([zero, slope, one], axis=-1)
        )
        slope = d[:, 1] / d[:, 2]
        return p[:, 1] + slope * (self.vertex + z_plane - p[:, 2]), slope

    def _color(self, z_object):
        """Return the axial and lateral color, which mirrors do not have."""
        zero = np.zeros(np.shape(z_object))
        return zero, zero

    def _stop_shift(self, z_object, h_lens, H, z_stop):
        """Return the change in height of the chief ray, relative to the height of the axial ray."""
        y_a, u_a, y_c, u_c = self._rays(z_object)
        return -H * (y_c[0] + u_c[0] * z_stop) / (h_lens * (y_a[0] + u_a[0] * z_stop))

    def natural_stop(self, z_object):
        """
        Return the position of the stop that eliminates coma [mm].

        For a spherical mirror, this is the center of curvature.  It is behind
        a convex mirror, where the stop has to be the image of a real one.  A
        ``ValueError`` is raised if there is no spherical aberration, because
        the stop then has no effect on coma.

        Args:
            z_object:  object distance from vertex           [mm]
        """
        y_a, u_a, y_c, u_c = self._rays(z_object)
        tsc, cc = self._unit_aberrations(z_object)[:2]
        if abs(tsc * u_a[-1] * self.R**3) <= 1e-12:
            raise ValueError("No position of the stop changes the coma of a mirror without spherical aberration")
        Q = -cc / tsc
        return -divide(y_c[0] + Q * y_a[0], u_c[0] + Q * u_a[0])

    def reflect_exact(self, xyz, uvw):
        """
        Reflect exact rays.

        The arguments may be arrays with a last axis of length 3.  Rays that
        miss the mirror return ``nan``.  The diameter of the mirror is ignored.

        Args:
            xyz:  a point on each ray                        [mm]
            uvw:  direction of each ray                      [-]

        Returns:
            points on the mirror, and unit vectors along the reflected rays
        """
        p = np.array(xyz, dtype=float) - np.array([0, 0, self.vertex])
        d = np.array(uvw, dtype=float)
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)

        # the surface is x**2 + y**2 + (1+K)*z**2 - 2*R*z = 0
        weights = np.array([1, 1, 1 + self.K])
        z_axis = np.array([0, 0, self.R])
        # starting at the plane of the vertex keeps rounding errors small
        p = p - d * (p[..., 2:] / d[..., 2:])
        a = np.sum(weights * d * d, axis=-1, keepdims=True)
        b = np.sum((weights * p - z_axis) * d, axis=-1, keepdims=True)
        c = np.sum(weights * p * p, axis=-1, keepdims=True)
        with np.errstate(invalid="ignore"):
            root = np.sqrt(b**2 - a * c)
        # this is the intersection closest to the vertex
        p = p - d * c / (b + np.copysign(root, b))

        normal = weights * p - z_axis
        normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
        d = d - 2 * np.sum(d * normal, axis=-1, keepdims=True) * normal
        return p + np.array([0, 0, self.vertex]), d


class Conic(Spherical):
    """
    Mirror with the shape of a conic section that is rotated about the axis.

    The conic constant `K` is less than -1 for a hyperboloid, -1 for a
    paraboloid, between -1 and 0 for an ellipsoid, 0 for a sphere, and
    positive for an ellipsoid that is flattened along the axis.
    """

    def __init__(self, R, K, n_env=1, vertex=0, D=None):
        """
        Create a conic mirror.

        Args:
            R (float): Radius of curvature at the vertex.
            K (float): Conic constant.
            n_env (float): Refractive index of the surrounding medium.
            vertex (float): Vertex location of the mirror surface.
            D (float | None): Diameter of the mirror.
        """
        self.K = K
        super().__init__(R, n_env=n_env, vertex=vertex, D=D)

    @staticmethod
    def for_object(R, z_object, **kwargs):
        """
        Return the mirror without spherical aberration for an object on the axis.

        The object and its image are at the two foci of the conic.

        Args:
            R (float): Radius of curvature at the vertex.
            z_object (float): Object distance from vertex [mm].
            **kwargs: Other arguments of the mirror.
        """
        if z_object == 0:
            raise ValueError("The object cannot touch the mirror")
        # curvatures of the light in front of and behind the mirror
        before = divide(1, z_object)
        after = 2 / R - before
        return Conic(R, -(((before - after) / (before + after)) ** 2), **kwargs)

    def semi_diameter(self):
        """Return mirror semi-diameter used for drawing/layout rays."""
        limit = np.inf if self.K <= -1 else 0.99 * abs(self.R) / np.sqrt(1 + self.K)
        return min(super().semi_diameter(), limit)

    def on_surface(self, x, y, z):
        """
        Return True if (x,y,z) is on surface.

        Args:
            x (float): x position.
            y (float): y position.
            z (float): Axial position.
        """
        return abs(z - self.vertex - self.sag(np.hypot(x, y))) < 1e-8

    def normal(self, x, y, z, draw=True):
        """
        Return direction cosines of outward normal at point (x,y,z).

        Args:
            x (float): x position.
            y (float): y position.
            z (float): Axial position.
            draw (bool): If True, draw a line from the surface to the axis.
        """
        if not self.on_surface(x, y, z):
            raise ValueError("point must be on the surface")
        u, v, w = x, y, (1 + self.K) * (z - self.vertex) - self.R
        length = np.sqrt(u**2 + v**2 + w**2)
        if draw:
            plt.plot([z - w, z], [0, y], "b:")
        return u / length, v / length, w / length


class Parabolic(Conic):
    """Parabolic mirror, which has no spherical aberration for a distant object."""

    def __init__(self, f, n_env=1, vertex=0, D=None):
        """
        Create a parabolic mirror.

        Args:
            f (float): Distance from the focal point to the mirror.  It is
                positive for a concave mirror and negative for a convex one.
            n_env (float): Refractive index of the surrounding medium.
            vertex (float): Vertex location of the mirror surface.
            D (float | None): Diameter of the mirror.
        """
        super().__init__(-2 * f, -1, n_env=n_env, vertex=vertex, D=D)
