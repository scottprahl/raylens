"""
Paraxial models and drawing helpers for single spherical interfaces.

This module provides the building blocks used across raylens for
surface-by-surface optics:

1. `Spherical` for first-order imaging and third-order aberration terms at one
   spherical refracting surface.
2. `Stop` and `Object` helpers for visual layout diagrams.
3. `draw_arrow` for lightweight annotation of object/image arrows.

`Spherical` exposes common design quantities such as optical power, effective
focal length, front/back focal lengths, image/object distance, and transverse
or axial magnification. It also includes paraxial ray update methods for
single-surface propagation workflows.

Conventions:
    - `z` is the optical-axis coordinate and `y` is transverse height.
    - `R` uses the module's spherical-surface sign convention.
    - `n_before` and `n_after` define the media before and after the interface.
    - Lengths are in mm, and powers are in diopters.

Examples:
    Compute basic imaging properties of a refracting surface::

        from raylens import surface

        s = surface.Spherical(n_before=1.0, n_after=1.5, R=100.0, vertex=0.0)
        print(f"Power: {s.power():.2f} diopters")
        print(f"EFL: {s.EFL():.2f}")
        print(f"Image distance for z_object=-300: {s.image_distance(-300.0):.2f}")

    Propagate a paraxial ray through one surface and then to the next plane::

        y0, u0 = 5.0, 0.0
        d = 40.0
        y1, u1 = s.refract_and_move(y0, u0, d)
        print(y1, u1)

    Draw an object and an aperture stop in a layout plot::

        import matplotlib.pyplot as plt
        from raylens import surface

        obj = surface.Object(vertex=-150.0, height=20.0)
        stop = surface.Stop(vertex=-40.0, D=10.0)
        obj.draw("Object")
        stop.draw("Stop")
        plt.axhline(0, color="k", linestyle=":")
        plt.show()
"""

import numpy as np
import matplotlib.pyplot as plt
from raylens._paraxial_math import divide, magnification

__all__ = ["draw_arrow", "Spherical", "Sphere", "Stop", "Object"]


def arc_points(R, semi_diameter, N):
    """Return points on a spherical or flat (infinite R) face with its vertex at z=0.

    Args:
        R (float): Radius of curvature.
        semi_diameter (float): Largest height of the points.
        N (int): Number of points.

    Returns:
        Arrays of axial positions and heights, from bottom to top.
    """
    if np.isinf(R):
        return np.zeros(N), np.linspace(-semi_diameter, semi_diameter, N)
    max_theta = np.arcsin(semi_diameter / abs(R))
    theta = np.linspace(-max_theta, max_theta, N)
    return R * (1 - np.cos(theta)), abs(R) * np.sin(theta)


def draw_arrow(x0, y0, xf, yf):
    """
    Draw an arrow on the current plt object.

    Args:
        x0 (float): x-coordinate of the start point.
        y0 (float): y-coordinate of the start point.
        xf (float): x-coordinate of the end point (arrow tip).
        yf (float): y-coordinate of the end point (arrow tip).
    """
    plt.annotate(
        "",  # No text
        xy=(xf, yf),  # Arrow tip (end point)
        xytext=(x0, y0),  # Start point
        arrowprops={"facecolor": "black", "shrink": 0.05},
    )


class Spherical:
    """
    A class to help to ray-trace spherical surfaces.

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    def __init__(self, n_before, n_after, R, vertex=0):
        """Initialize a new spherical surface object.

        Args:
            n_before (float): Refractive index before the first surface.
            n_after (float): Refractive index after the second surface.
            R (float): Radius of curvature of the spherical surface.
            vertex (float): Vertex location of the surface on the optical axis.
        """
        self.vertex = vertex
        self.R = R
        self.mu = n_before / n_after
        self.n_i = n_before
        self.n_t = n_after

    def __str__(self):
        """Describe self."""
        a = "vertex = %.3f" % (self.vertex)
        b = ", radius = %.3f" % self.R
        c = ", center = %.3f" % (self.vertex + self.R)
        return a + b + c

    def draw(self):
        """Draw representation in the zy-plane."""
        theta = np.radians(np.linspace(-15, 15, 50))
        if self.R > 0:
            theta += np.pi
        y = abs(self.R) * np.sin(theta)
        z = abs(self.R) * np.cos(theta) + self.vertex + self.R
        plt.plot(z, y, "k")

    def on_surface(self, x, y, z):
        """Return True if (x,y,z) is on surface.

        Args:
            x (Any): x parameter.
            y (Any): Transverse height.
            z (Any): Axial position.
        """
        zz = z - self.vertex - self.R
        return abs(x**2 + y**2 + zz**2 - self.R**2) < 1e-8

    def normal(self, x, y, z, draw=True):
        """Return direction cosines of outward normal at point (x,y,z).

        Args:
            x (Any): x parameter.
            y (Any): Transverse height.
            z (Any): Axial position.
            draw (bool): If True, draw the operation in the current plot.
        """
        if not self.on_surface(x, y, z):
            raise ValueError("point must be on the spherical surface")
        z0 = self.vertex + self.R  # center of sphere
        RR = abs(self.R)
        u = x / RR
        v = y / RR
        w = (z - z0) / RR
        if draw:
            plt.plot([z0, z], [0, y], "b:")
        return u, v, w

    def _power(self):
        """Return optical power of surface [1/mm]."""
        return (self.n_t - self.n_i) / self.R

    def power(self):
        """Return optical power of surface [diopters]."""
        return 1000 * self._power()

    def EFL(self):
        """Effective focal length of spherical lens surface [mm]."""
        return divide(1, self._power())

    def BFL(self):
        """Back focal length of a lens surface [mm]."""
        return divide(self.n_t, self._power())

    def FFL(self):
        """Front focal length of a lens surface [mm]."""
        return -divide(self.n_i, self._power())

    def image_distance(self, z_object):
        """Location of the image of an object created by spherical surface.

        Args:
            z_object - distance from surface to object [mm]

            z_object (float): Object distance referenced from the first vertex.

        Returns:
            image distance from surface [mm]
        """
        return divide(self.n_t, divide(self.n_i, z_object) + self._power())

    def object_distance(self, z_image):
        """Location of an object needed to create image by spherical surface.

        Args:
            z_image - distance from surface to object [mm]

            z_image (float): Image distance referenced from the second vertex.

        Returns:
            object distance from surface [mm]
        """
        return -divide(self.n_i, self._power() - divide(self.n_t, z_image))

    def transverse_magnification(self, z_object):
        """Magnification of the image by an object created by spherical surface.

        Args:
            z_object - distance from surface to object [mm]

            z_object (float): Object distance referenced from the first vertex.

        Returns:
            image distance from surface [mm]
        """
        return magnification(-self._power(), 1, -z_object / self.n_i)

    def axial_magnification(self, z_object):
        """Magnification of the image by an object created by spherical surface.

        Args:
            z_object - distance from surface to object [mm]

            z_object (float): Object distance referenced from the first vertex.

        Returns:
            axial magnification after passing through surface
        """
        return self.n_t / self.n_i * self.transverse_magnification(z_object) ** 2

    def refract(self, y, u):
        """Refract at surface and return exit angle.

        (assumes principal ray passes through center of surface)

        Args:
            u        - incident angle                          [radians]
            y        - height ray hits surface                 [mm]

            y (Any): Transverse height.
            u (Any): Paraxial ray angle.

        Returns:
            refracted angle [radians]
        """
        u_prime = self.mu * u - y * (1 - self.mu) / self.R
        return u_prime

    def refract_and_move(self, y, u, d):
        """Refract at surface and then move a distance along optical axis.

        (assumes principal ray passes through center of surface)

        Args:
            u        - incident angle                          [radians]
            y        - height ray hits surface                 [mm]
            d        - distance to move after refraction       [mm]

            y (Any): Transverse height.
            u (Any): Paraxial ray angle.
            d (float): Distances between successive surfaces.

        Returns:
            height and angle after bending and moving          [radians, mm]
        """
        u_prime = self.mu * u - y * (1 - self.mu) / self.R
        y_prime = y + u_prime * d
        return y_prime, u_prime

    def aberrations(self, y_axial, u_axial, y_chief, u_chief):
        """Seidel aberrations created by spherical surface.

        Args:
            y_axial  - axial ray height at surface             [mm]
            u_axial  - axial ray angle at surface              [radians]
            y_chief  - chief ray height at surface             [mm]
            u_chief  - chief ray angle at surface              [radians]

            y_axial (float): y_axial parameter.
            u_axial (float): u_axial parameter.
            y_chief (float): y_chief parameter.
            u_chief (float): u_chief parameter.

        Returns:
            image distance from surface [mm]
        """
        invariant = self.n_i * (y_chief * u_axial - y_axial * u_chief)
        u_axial_prime = self.refract(y_axial, u_axial)
        u_chief_prime = self.refract(y_chief, u_chief)

        i_axial = y_axial / self.R + u_axial
        i_chief = y_chief / self.R + u_chief

        factor = self.mu * (self.n_t - self.n_i) / (2 * invariant)
        B_axial = factor * y_axial * (u_axial_prime + i_axial)
        B_chief = factor * y_chief * (u_chief_prime + i_chief)

        tsc = B_axial * i_axial**2
        cc = B_axial * i_axial * i_chief
        tac = B_axial * i_chief**2
        tpc = (1 - self.mu) / self.R * invariant / (2 * self.n_i)
        dc = B_chief * i_axial * i_chief + 0.5 * (u_chief_prime**2 - u_chief**2)
        return np.array([tsc, cc, tac, tpc, dc])


class Sphere:
    """Geometric sphere helper for exact-ray intersection examples."""

    def __init__(self, xyz=(0, 0, 0), R=1.0, n=1.0):
        """Initialize a sphere.

        Args:
            xyz: Center of the sphere.
            R: Sphere radius.
            n: Refractive index placeholder kept for compatibility.
        """
        self.xyz = np.array(xyz, dtype=float)
        self.radius = float(R)
        self.n = float(n)

    def __str__(self):
        """Return a compact human-readable representation."""
        a = "center=[%.3f,%.3f,%.3f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = ", radius = %f" % self.radius
        return a + b

    def __repr__(self):
        """Return an unambiguous representation."""
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        return "Sphere(" + a + ", %f)" % self.radius

    def unit_normal_at(self, point):
        """Return outward unit normal at a point on the sphere."""
        p = np.asarray(point, dtype=float)
        diff = p - self.xyz
        mag = np.linalg.norm(diff)
        if mag == 0:
            raise ValueError("point must not equal sphere center")
        return diff / mag

    def distance(self, ray):
        """Return nearest positive intersection distance with ``ray``.

        The ray must provide ``xyz`` and ``uvw`` attributes.
        """
        if not hasattr(ray, "xyz") or not hasattr(ray, "uvw"):
            raise TypeError("ray must provide xyz and uvw attributes")

        origin = np.asarray(ray.xyz, dtype=float)
        direction = np.asarray(ray.uvw, dtype=float)
        os_vec = origin - self.xyz
        b = 2 * np.dot(direction, os_vec)
        c = np.dot(os_vec, os_vec) - self.radius * self.radius

        disc = b * b - 4 * c
        if disc < 0:
            return np.inf

        root = np.sqrt(disc)
        d1 = (-b - root) / 2
        d2 = (-b + root) / 2

        if d1 > 1e-6:
            return d1
        if d2 > 1e-6:
            return d2
        return np.inf

    def draw_zy(self, ymax=np.inf, side="both"):
        """Draw sphere cross section in the ``z-y`` plane."""
        rr = np.sqrt(self.radius**2 - self.xyz[0] ** 2)
        y = np.linspace(max(-ymax, self.xyz[1] - rr), min(ymax, self.xyz[1] + rr), 50)
        r = rr**2 - (y - self.xyz[1]) ** 2
        np.place(r, r < 0, 0)
        z = np.sqrt(r)
        if side in ("both", "right"):
            plt.plot(z + self.xyz[2], y, "k")
        if side in ("both", "left"):
            plt.plot(-z + self.xyz[2], y, "k")


class Stop:
    """Aperture stops."""

    def __init__(self, vertex, D):
        """Initialize an aperture stop.

        Args:
            z        - position of aperture
            d        - diameter of aperture

            vertex (Any): Vertex location on the optical axis.
            D (Any): Clear aperture diameter.
        """
        self.vertex = vertex
        self.D = D

    def draw(self, text=""):
        """Draw the aperture.

        Args:
            text     - a label for the aperture

            text (bool): If True, annotate the drawing with labels.

        Returns:
            nothing
        """
        tbar = 2
        r = abs(self.D / 2)
        z = self.vertex
        plt.plot([z - tbar, z + tbar], [r, r], color="b")
        plt.plot([z - tbar, z + tbar], [-r, -r], color="b")
        plt.plot([z, z], [r, 5 * r], color="b")
        plt.plot([z, z], [-r, -5 * r], color="b")
        plt.text(z, -r, text, ha="right", va="top")


class Object:
    """An arrow class for objects."""

    def __init__(self, vertex, height):
        """Initialize the arrow object.

        Args:
            vertex        - position of object
            height        - height of object

            vertex (Any): Vertex location on the optical axis.
            height (Any): height parameter.
        """
        self.vertex = vertex
        self.height = height

    def draw(self, text=""):
        """Draw a vertical arrow with base on the optical axis.

        Args:
            text       - a label for the arrow
            arrow_size - relative size of arrow head

            text (bool): If True, annotate the drawing with labels.

        Returns:
            nothing
        """
        z = self.vertex
        h = self.height

        plt.plot([z, z], [0, h], color="k", lw=3)

        if h > 0:
            plt.scatter([z], [h], color="k", marker=10, s=90)
        else:
            plt.scatter([z], [h], color="k", marker=11, s=90)

        if text != "":
            plt.text(z, 0, text, ha="center", va="top")
