"""
Paraxial and exact ray primitives used throughout raylens.

This module defines lightweight ray objects for propagating and bending rays
through optical systems:

1. `Ray`: a simple geometric 3D ray with point + direction vector.
2. `Paraxial`: a 2D small-angle model in the `(z, y)` plane.
3. `Exact`: a 3D direction-cosine model for non-paraxial geometry.

Both classes support axial propagation and plotting helpers, and both can
interact with spherical interfaces from `raylens.surface`.

For multi-surface systems, use `raylens.sequential.SequentialSystem` (or the
top-level `trace_paraxial(...)` / `trace_exact(...)` helpers) to apply a
shared sequential workflow across both models.

Conventions:
    - `z` is the optical-axis coordinate.
    - `y` is transverse height in the plotted meridional plane.
    - `u` (and `v`, `w` for exact rays) are direction components/angles.
    - Keep units consistent for position and curvature inputs.

Examples:
    Propagate and bend a paraxial ray at a spherical interface::

        from raylens import ray, surface

        s = surface.Spherical(n_before=1.0, n_after=1.5, R=100.0, vertex=0.0)
        r = ray.Paraxial(z=-50.0, y=8.0, u=0.0)
        r.move(50.0, draw=False)   # move to vertex plane
        r.bend(s)                  # paraxial refraction at the surface
        r.move(40.0, draw=False)
        print(r)

    Trace an exact 3D ray to a spherical surface and refract it::

        from raylens import ray, surface

        s = surface.Spherical(n_before=1.0, n_after=1.5, R=80.0, vertex=0.0)
        r = ray.Exact(xyz=(0.0, 2.0, -30.0), uvw=(0.0, 0.0, 1.0))
        r.move_and_bend(s, t=30.0, draw=False)
        print(r)
"""

import numpy as np
import matplotlib.pyplot as plt

__all__ = ["Ray", "Paraxial", "Exact"]


def _normalize(v):
    """Return normalized copy of vector ``v``."""
    vv = np.array(v, dtype=float)
    n = np.linalg.norm(vv)
    if n == 0:
        raise ValueError("vector must be non-zero")
    return vv / n


class Ray:
    """A simple geometric 3D ray specified by point and direction."""

    def __init__(self, xyz=(0, 0, 0), uvw=(0, 0, 1)):
        """Initialize a geometric 3D ray.

        Args:
            xyz: Starting point.
            uvw: Direction vector.
        """
        self.xyz = np.array(xyz, dtype=float)
        self.uvw = _normalize(uvw)

    def __str__(self):
        """Describe self with an implicit direction-normalization check."""
        a = "xyz=[%.3f,%.3f,%.3f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "uvw=[%.3f,%.3f,%.3f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        length = np.linalg.norm(self.uvw)
        return a + ", " + b + " norm=%.4f" % length

    def __repr__(self):
        """Return an unambiguous representation."""
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "[%f,%f,%f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        return "Ray(" + a + ", " + b + ")"

    def move(self, d, draw_zy=False, **kwargs):
        """Advance the ray by path length ``d``.

        Args:
            d: Distance along current direction.
            draw_zy: If True, draw segment in the ``z-y`` view.
            **kwargs: Optional drawing kwargs forwarded to ``plt.plot``.
        """
        dest = self.xyz + d * self.uvw
        if draw_zy:
            plt.plot([self.xyz[2], dest[2]], [self.xyz[1], dest[1]], **kwargs)
        self.xyz = dest

    def reflect_from_plane(self, plane):
        """Reflect the ray from a plane normal."""
        normal = _normalize(plane.uvw)
        self.uvw = _normalize(self.uvw - 2 * np.dot(self.uvw, normal) * normal)


class Paraxial:
    """A 2D ray specified by a starting point (z,y) and paraxial angle u."""

    def __init__(self, z, y, u):
        """
        Initialize a paraxial ray.

        Args:
            z: position along optical axis   [m]
            y: height above optical axis     [m]
            u: paraxial angle                [radians]
        """
        self.z = z
        self.y = y
        self.u = u

    def __str__(self):
        """Describe self."""
        return "z=%.2f y=%.2f u=%.4f" % (self.z, self.y, self.u)

    def move(self, t, draw=True, **kwargs):
        """Move ray a distance t along optical axis.

        Args:
            t:    distance to move along optical axis   [m]
            draw: boolean if drawing is desired         [True]

            **kwargs (Any): Additional keyword arguments forwarded internally.
        """
        yp = self.y - t * self.u
        zp = self.z + t

        if draw:
            plt.plot([self.z, zp], [self.y, yp], **kwargs)

        self.y = yp
        self.z = zp

    def move_to_plane(self, z_plane, draw=True, **kwargs):
        """Move ray to z plane on optical axis.

        Args:
            z_plane (float): Axial position of the destination plane.
            draw (bool): If True, draw the operation in the current plot.
            **kwargs (Any): Additional keyword arguments forwarded internally.
        """
        self.move(z_plane - self.z, draw=draw, **kwargs)

    def bend(self, surface):
        """
        Refract ray at surface.

        Feder section A (complicated because we use direction cosines)

        Args:
            surface: Surface object
        """
        self.u = (1 - surface.mu) / surface.R * self.y + surface.mu * self.u

    def move_and_bend(self, surface, t, draw=True, **kwargs):
        """Move ray to surface and refract at that surface.

        Args:
            surface: Surface object
            t:       distance to move along optical axis   [m]
            draw:    boolean if drawing is desired         [True]

            **kwargs (Any): Additional keyword arguments forwarded internally.
        """
        self.move(t, draw=draw, **kwargs)
        self.bend(surface)


class Exact:
    """A 3D ray specified by a starting point and a set of direction cosines."""

    def __init__(self, xyz, uvw):
        """
        Initialize a 3D ray.

        Args:
            xyz: array describing the starting point for the ray
            uvw: array with the direction cosines
        """
        self.x = xyz[0]
        self.y = xyz[1]
        self.z = xyz[2]
        self.u = uvw[0]
        self.v = uvw[1]
        self.w = uvw[2]

    def __str__(self):
        """Describe self with implicit check on direction cosines."""
        a = "xyz=[%.3f,%.3f,%.3f]" % (self.x, self.y, self.z)
        b = "uvw=[%.3f,%.3f,%.3f]" % (self.u, self.v, self.w)
        length = np.sqrt(self.u**2 + self.v**2 + self.w**2)
        return a + ", " + b + " norm=%.4f" % length

    def move(self, t, draw=True, **kwargs):
        """
        Move ray to new coordinate along optical axis.

        Args:
            t:    distance to move along optical axis   [m]
            draw: boolean if drawing is desired         [True]
            **kwargs (Any): Additional keyword arguments forwarded to
                `matplotlib.pyplot.plot`.
        """
        L = t / self.w  # distance along the ray

        xp = self.x + L * self.u
        yp = self.y + L * self.v
        zp = self.z + t

        if draw:
            plt.plot([self.z, zp], [self.y, yp], **kwargs)

        self.x = xp
        self.y = yp
        self.z = zp

    def move_to_plane(self, z_plane, draw=True, **kwargs):
        """Move ray to z plane on optical axis.

        Args:
            z_plane (float): Axial position of the destination plane.
            draw (bool): If True, draw the operation in the current plot.
            **kwargs (Any): Additional keyword arguments forwarded internally.
        """
        self.move(z_plane - self.z, draw=draw, **kwargs)

    def move_and_bend(self, surface, t, draw=True, **kwargs):
        """
        Move ray to surface and refract at that surface.

        1951 Feder paper (equations 1-9)

        The ray stops where it meets the curved surface, and not at the vertex.

        Args:
            surface: Surface object
            t:       distance along optical axis to the vertex.  Not used, because
                     surface.vertex gives the position.  It is here so that the call
                     is the same as for `Paraxial`.
            draw:    boolean if drawing is desired         [True]
            **kwargs (Any): Additional keyword arguments forwarded to
                `matplotlib.pyplot.plot`.
        """
        del t
        original_z = self.z
        self.z -= surface.vertex  # Feder's equations have the origin at the vertex

        e = -self.u * self.x - self.v * self.y - self.w * self.z
        M1z = self.z + e * self.w
        M12 = self.x**2 + self.y**2 + self.z**2 - e**2

        E1 = np.sqrt(self.w**2 - (M12 / surface.R - 2 * M1z) / surface.R)
        L = e + (M12 / surface.R - 2 * M1z) / (self.w + E1)

        xp = self.x + L * self.u
        yp = self.y + L * self.v
        zp = self.z + L * self.w

        E1p = np.sqrt(1 - surface.mu**2 * (1 - E1**2))
        g1 = E1p - surface.mu * E1
        self.u = surface.mu * self.u - g1 / surface.R * xp
        self.v = surface.mu * self.v - g1 / surface.R * yp
        self.w = surface.mu * self.w - g1 / surface.R * zp + g1

        zp += surface.vertex
        if draw:
            plt.plot([original_z, zp], [self.y, yp], **kwargs)

        self.x = xp
        self.y = yp
        self.z = zp
