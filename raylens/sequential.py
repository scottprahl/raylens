"""Sequential tracing through ordered spherical surfaces.

This module provides a shared pipeline for tracing rays through a sequence of
surfaces so paraxial and exact tracing follow the same surface-by-surface
workflow.

Public API:
    - `SequentialSystem`: reusable system object with
      `trace_paraxial(...)` and `trace_exact(...)`.
    - `trace_paraxial(...)` / `trace_exact(...)`: convenience functions for
      one-shot traces over a surface sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .ray import Exact, Paraxial


def _ray_plot_kwargs(draw: bool, **kwargs):
    """Return line kwargs for one traced ray.

    When drawing and no explicit color is supplied, reserve one color from the
    current axes cycle and reuse it for all segments of the same ray.
    """
    plot_kwargs = dict(kwargs)
    if draw and "color" not in plot_kwargs and "c" not in plot_kwargs:
        plot_kwargs["color"] = plt.gca()._get_lines.get_next_color()  # pylint: disable=protected-access
    return plot_kwargs


@dataclass(frozen=True)
class SequentialSystem:
    """Ordered spherical surfaces for paraxial and exact tracing.

    Args:
        surfaces: Sequence of spherical-like surfaces in axial order.
        default_z_plane: Optional default output plane used when a trace call
            omits `z_plane`.
    """

    surfaces: tuple[object, ...]
    default_z_plane: float | None = None

    def __init__(self, surfaces: Sequence[object], default_z_plane: float | None = None):
        """Check and store the surfaces."""
        surf_tuple = tuple(surfaces)
        for i, surf in enumerate(surf_tuple):
            missing = [name for name in ("vertex", "mu", "R") if not hasattr(surf, name)]
            if missing:
                msg = f"surface[{i}] is missing required attributes: {', '.join(missing)}"
                raise TypeError(msg)
        object.__setattr__(self, "surfaces", surf_tuple)
        object.__setattr__(self, "default_z_plane", default_z_plane)

    def _trace_steps(self, z_object: float):
        """Yield `(surface, delta_z)` steps from object plane to each surface."""
        previous_z = z_object
        for current_surface in self.surfaces:
            yield current_surface, current_surface.vertex - previous_z
            previous_z = current_surface.vertex

    def _output_plane(self, z_object: float, z_plane: float | None) -> float:
        """Return tracing output plane.

        Preference order:
            1. `z_plane` argument
            2. `default_z_plane` from system construction
            3. inferred one-surface spacing beyond last surface
        """
        if z_plane is not None:
            return z_plane
        if self.default_z_plane is not None:
            return self.default_z_plane
        if len(self.surfaces) == 0:
            raise ValueError("z_plane must be provided when tracing a system with no surfaces")
        if len(self.surfaces) == 1:
            spacing = self.surfaces[0].vertex - z_object
        else:
            spacing = self.surfaces[-1].vertex - self.surfaces[-2].vertex
        return self.surfaces[-1].vertex + spacing

    def trace_paraxial(
        self,
        z_object: float,
        h_ray: float,
        *,
        z_plane: float | None = None,
        u_start: float | None = None,
        draw: bool = False,
        **kwargs,
    ) -> Paraxial:
        """Trace one paraxial ray through this sequential system.

        Args:
            z_object: Starting axial coordinate of the ray.
            h_ray: Starting ray height.
            z_plane: Optional output plane; defaults to inferred plane.
            u_start: Optional starting paraxial angle. If omitted, the ray
                is aimed at the origin (`-h_ray / z_object`).
            draw: If True, draw segments with matplotlib.
            **kwargs: Plot keyword arguments forwarded to paraxial moves.

        Returns:
            Final `raylens.ray.Paraxial` ray state.
        """
        plot_kwargs = _ray_plot_kwargs(draw, **kwargs)

        if u_start is None:
            if z_object == 0:
                raise ValueError("z_object must be non-zero when u_start is omitted")
            u_start = -h_ray / z_object

        traced_ray = Paraxial(z_object, h_ray, u_start)
        for current_surface, delta_z in self._trace_steps(z_object):
            traced_ray.move_and_bend(current_surface, delta_z, draw=draw, **plot_kwargs)

        traced_ray.move_to_plane(self._output_plane(z_object, z_plane), draw=draw, **plot_kwargs)
        return traced_ray

    def trace_exact(
        self,
        z_object: float,
        h_ray: float,
        *,
        z_plane: float | None = None,
        uvw_start: tuple[float, float, float] | None = None,
        draw: bool = False,
        **kwargs,
    ) -> Exact:
        """Trace one exact ray through this sequential system.

        Args:
            z_object: Starting axial coordinate of the ray.
            h_ray: Starting ray height.
            z_plane: Optional output plane; defaults to inferred plane.
            uvw_start: Optional `(u, v, w)` launch direction cosines. If
                omitted, the ray is aimed at the origin, as in
                `trace_paraxial`.
            draw: If True, draw segments with matplotlib.
            **kwargs: Plot keyword arguments forwarded to exact moves.

        Returns:
            Final `raylens.ray.Exact` ray state.
        """
        plot_kwargs = _ray_plot_kwargs(draw, **kwargs)

        if uvw_start is None:
            if z_object == 0:
                raise ValueError("z_object must be non-zero when uvw_start is omitted")
            theta = np.arctan(h_ray / z_object)
            uvw_start = (0.0, float(np.sin(theta)), float(np.cos(theta)))

        traced_ray = Exact(xyz=(0.0, h_ray, z_object), uvw=uvw_start)
        for current_surface, delta_z in self._trace_steps(z_object):
            traced_ray.move_and_bend(current_surface, delta_z, draw=draw, **plot_kwargs)

        traced_ray.move_to_plane(self._output_plane(z_object, z_plane), draw=draw, **plot_kwargs)
        return traced_ray


def trace_paraxial(
    z_object: float,
    h_ray: float,
    surfaces: Sequence[object],
    *,
    z_plane: float | None = None,
    u_start: float | None = None,
    draw: bool = False,
    **kwargs,
) -> Paraxial:
    """Trace one paraxial ray through an ordered list of surfaces."""
    return SequentialSystem(surfaces).trace_paraxial(
        z_object,
        h_ray,
        z_plane=z_plane,
        u_start=u_start,
        draw=draw,
        **kwargs,
    )


def trace_exact(
    z_object: float,
    h_ray: float,
    surfaces: Sequence[object],
    *,
    z_plane: float | None = None,
    uvw_start: tuple[float, float, float] | None = None,
    draw: bool = False,
    **kwargs,
) -> Exact:
    """Trace one exact ray through an ordered list of surfaces."""
    return SequentialSystem(surfaces).trace_exact(
        z_object,
        h_ray,
        z_plane=z_plane,
        uvw_start=uvw_start,
        draw=draw,
        **kwargs,
    )


__all__ = ["SequentialSystem", "trace_paraxial", "trace_exact"]
