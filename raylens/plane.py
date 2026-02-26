"""Exact geometric plane helper.

This module provides a simple 3D plane primitive used by exact ray examples:

- intersection distance from a ray to the plane,
- ``z-y`` drawing helper for meridional diagrams,
- point-in-plane membership check.

The class accepts either legacy-style rays with ``xyz``/``uvw`` attributes or
``raylens.ray.Exact`` rays with ``x, y, z, u, v, w`` attributes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

__all__ = ["Plane"]


def _as_vector3(vec, *, name):
    """Return ``vec`` as a float 3-vector."""
    out = np.asarray(vec, dtype=float)
    if out.shape != (3,):
        raise ValueError(f"{name} must be a length-3 vector")
    return out


def _normalize(vec, *, name):
    """Return normalized copy of ``vec``."""
    nrm = float(np.linalg.norm(vec))
    if nrm == 0:
        raise ValueError(f"{name} must be non-zero")
    return vec / nrm


def _ray_point_direction(ray):
    """Return ray point and direction arrays from supported ray objects."""
    if hasattr(ray, "xyz") and hasattr(ray, "uvw"):
        xyz = _as_vector3(ray.xyz, name="ray.xyz")
        uvw = _as_vector3(ray.uvw, name="ray.uvw")
        return xyz, uvw

    attrs = ("x", "y", "z", "u", "v", "w")
    if all(hasattr(ray, name) for name in attrs):
        xyz = np.array([ray.x, ray.y, ray.z], dtype=float)
        uvw = np.array([ray.u, ray.v, ray.w], dtype=float)
        return xyz, uvw

    msg = "ray must provide either xyz/uvw or x,y,z,u,v,w attributes"
    raise TypeError(msg)


class Plane:
    """A 3D plane represented by one point and a unit normal."""

    def __init__(self, xyz=(0, 0, 0), uvw=(0, 0, 1)):
        """Initialize a plane.

        Args:
            xyz: A point on the plane.
            uvw: A normal vector to the plane.
        """
        self.xyz = _as_vector3(xyz, name="xyz")
        self.uvw = _normalize(_as_vector3(uvw, name="uvw"), name="uvw")
        self.D = -float(np.dot(self.xyz, self.uvw))

    def __str__(self):
        """Return a compact human-readable representation."""
        a = "xyz=[%.3f,%.3f,%.3f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "uvw=[%.3f,%.3f,%.3f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        return a + ", " + b + " D=%f" % self.D

    def __repr__(self):
        """Return an unambiguous representation."""
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "[%f,%f,%f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        return "Plane(" + a + ", " + b + ")"

    def distance(self, ray):
        """Return signed intersection distance from ``ray`` to this plane.

        Args:
            ray: Supported ray object.

        Returns:
            Distance along the ray direction to the plane, or ``np.inf`` if
            the ray is parallel to the plane.
        """
        point, direction = _ray_point_direction(ray)
        cos_angle = float(np.dot(direction, self.uvw))
        if abs(cos_angle) < 1e-12:
            return np.inf
        return -(float(np.dot(point, self.uvw)) + self.D) / cos_angle

    def is_in_plane(self, point, *, tol=1e-6):
        """Return whether ``point`` lies on this plane within tolerance."""
        p = _as_vector3(point, name="point")
        return abs(float(np.dot(p, self.uvw)) + self.D) <= tol

    def draw_zy(self, ymin=0, ymax=1, zmin=0, zmax=1):
        """Draw a clipped segment of the plane in the ``z-y`` view."""
        if self.uvw[2] != 0:
            ymn = ymin
            ymx = ymax
            zmn = -(self.D + self.uvw[1] * ymin) / self.uvw[2]
            zmx = -(self.D + self.uvw[1] * ymax) / self.uvw[2]
            zmn = max(zmin, zmn)
            zmx = min(zmax, zmx)
            plt.plot([zmn, zmx], [ymn, ymx], "k")
            return

        if self.uvw[1] != 0:
            ymn = -(self.D + self.uvw[2] * zmin) / self.uvw[1]
            ymx = -(self.D + self.uvw[2] * zmax) / self.uvw[1]
            ymn = max(ymn, ymin)
            ymx = min(ymx, ymax)
            zmn = zmin
            zmx = zmax
            plt.plot([zmn, zmx], [ymn, ymx], "k")
