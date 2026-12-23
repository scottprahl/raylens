"""Geometric prism helper built from three planar faces.

This module provides a simple exact-geometry prism primitive used by
notebook-style ray tracing:

- nearest intersection with any prism face,
- face-normal lookup at a hit point,
- refraction at entry/exit interfaces using Snell's law,
- optional one-call trace through two interfaces.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Prism", "refract_direction"]


def _unit(vec):
    """Return ``vec`` normalized to unit length."""
    vv = np.asarray(vec, dtype=float)
    nrm = float(np.linalg.norm(vv))
    if nrm == 0:
        raise ValueError("vector must be non-zero")
    return vv / nrm


def refract_direction(direction, normal, n_incident, n_transmitted):
    """Return refracted direction using Snell's law.

    On total internal reflection, this returns the reflected direction.
    """
    u_in = _unit(direction)
    n_hat = _unit(normal)

    # Use a normal that points against the incoming direction.
    cos_i = -float(np.dot(n_hat, u_in))
    if cos_i < 0:
        n_hat = -n_hat
        cos_i = -float(np.dot(n_hat, u_in))

    eta = float(n_incident) / float(n_transmitted)
    k = 1.0 - eta**2 * (1.0 - cos_i**2)

    if k < 0:
        return _unit(u_in + 2.0 * cos_i * n_hat)

    out = eta * u_in + (eta * cos_i - np.sqrt(k)) * n_hat
    return _unit(out)


class Prism:
    """A triangular prism represented by three planar faces."""

    def __init__(self, A, B, C, n):
        """Initialize a prism.

        Args:
            A: First face as a ``raylens.plane.Plane`` instance.
            B: Second face as a ``raylens.plane.Plane`` instance.
            C: Third face as a ``raylens.plane.Plane`` instance.
            n: Refractive index inside the prism.
        """
        self.A = A
        self.B = B
        self.C = C
        self.n = float(n)

    @property
    def faces(self):
        """Return prism faces as an ordered tuple ``(A, B, C)``."""
        return (self.A, self.B, self.C)

    def __str__(self):
        """Return a compact human-readable representation."""
        return "\n".join((str(self.A), str(self.B), str(self.C), f"n={self.n:.6f}"))

    def __repr__(self):
        """Return an unambiguous representation."""
        return f"Prism({self.A!r}, {self.B!r}, {self.C!r}, n={self.n!r})"

    def draw_zy(self, ymin=None, ymax=1, zmin=-np.inf, zmax=np.inf):
        """Draw all three prism faces in the ``z-y`` plane."""
        for face in self.faces:
            face.draw_zy(ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)

    def face_index_at(self, point, *, tol=1e-6):
        """Return index of the face containing ``point`` or ``None``."""
        p = np.asarray(point, dtype=float)
        for idx, face in enumerate(self.faces):
            if face.is_in_plane(p, tol=tol):
                return idx
        return None

    def unit_normal_at(self, point, *, tol=1e-6):
        """Return outward unit normal at ``point`` on prism surface."""
        idx = self.face_index_at(point, tol=tol)
        if idx is None:
            raise ValueError("point does not lie on any prism face")
        return self.faces[idx].uvw

    def nearest_hit(self, ray, *, tol=1e-6):
        """Return nearest forward hit as ``(distance, face_index)``."""
        distances = np.asarray([face.distance(ray) for face in self.faces], dtype=float)
        distances[~np.isfinite(distances)] = np.inf
        distances[distances <= tol] = np.inf
        idx = int(np.argmin(distances))
        d = float(distances[idx])
        if not np.isfinite(d):
            return np.inf, None
        return d, idx

    def distance(self, ray, *, tol=1e-6):
        """Return nearest positive distance from ``ray`` to prism faces."""
        d, _ = self.nearest_hit(ray, tol=tol)
        return d

    def refract(self, ray, outside=True, *, face_index=None, n_outside=1.0, tol=1e-6):
        """Return refracted direction for ``ray`` at a prism face.

        Args:
            ray: Ray with ``xyz`` and ``uvw`` attributes.
            outside: ``True`` for air-to-prism, ``False`` for prism-to-air.
            face_index: Optional explicit face index. If omitted, the face is
                inferred from ``ray.xyz``.
            n_outside: Refractive index outside the prism.
            tol: Tolerance used when inferring the hit face.
        """
        if face_index is None:
            face_index = self.face_index_at(ray.xyz, tol=tol)
        if face_index is None:
            raise ValueError("ray point is not on a prism face")

        normal = self.faces[face_index].uvw
        if outside:
            return refract_direction(ray.uvw, normal, n_outside, self.n)
        return refract_direction(ray.uvw, normal, self.n, n_outside)

    def trace_through(self, ray, *, draw_zy=True, n_outside=1.0, tol=1e-6):
        """Trace one ray through prism entry and exit surfaces.

        Returns:
            ``True`` on successful entry+exit intersections, otherwise ``False``.
        """
        d1, idx1 = self.nearest_hit(ray, tol=tol)
        if idx1 is None:
            return False
        ray.move(d1, draw_zy=draw_zy)
        ray.uvw = self.refract(ray, outside=True, face_index=idx1, n_outside=n_outside, tol=tol)

        d2, idx2 = self.nearest_hit(ray, tol=tol)
        if idx2 is None:
            return False
        ray.move(d2, draw_zy=draw_zy)
        ray.uvw = self.refract(ray, outside=False, face_index=idx2, n_outside=n_outside, tol=tol)
        return True
