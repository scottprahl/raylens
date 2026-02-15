"""Exact namespace for non-paraxial ray tracing.

Key exports:

- `Exact`: 3D ray primitive using direction cosines.
- `SequentialSystem`: shared ordered-surface tracer used by both exact and
  paraxial workflows.
- `trace_exact(...)`: one-shot convenience wrapper around
  `SequentialSystem.trace_exact(...)`.
"""

from ..ray import Exact
from ..sequential import SequentialSystem, trace_exact

__all__ = ["Exact", "SequentialSystem", "trace_exact"]
