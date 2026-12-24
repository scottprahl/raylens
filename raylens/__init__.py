"""Raylens package API.

Raylens exposes three explicit namespaces:

- `raylens.paraxial`: first-order optics models plus typed/dataclass
  boundaries.
- `raylens.exact`: exact direction-cosine ray primitives.
- `raylens.plotting`: paraxial layout and ray-diagram drawing helpers.

Shared sequential tracing API:

- `SequentialSystem`: one ordered-surface pipeline for both paraxial and
  exact traces.
- `trace_paraxial(...)` / `trace_exact(...)`: one-shot convenience wrappers.

Core optical modules remain importable directly from `raylens`.
"""

__all__ = [
    "paraxial",
    "exact",
    "plotting",
    "SequentialSystem",
    "trace_paraxial",
    "trace_exact",
    "plane",
    "prism",
    "surface",
    "thin",
    "two_lenses",
    "thick",
    "mirror",
    "telescope",
    "eyepiece",
    "microscope",
    "projector",
]

__version__ = "0.5.0"
__author__ = "Scott Prahl"
__email__ = "scott.prahl@oit.edu"
__copyright__ = "2020-2026, Scott Prahl"
__license__ = "MIT"
__url__ = "https://github.com/scottprahl/raylens"

from . import surface
from . import plane
from . import prism
from . import thin
from . import two_lenses
from . import thick
from . import mirror
from . import telescope
from . import eyepiece
from . import microscope
from . import projector
from . import paraxial
from . import exact
from . import plotting
from .sequential import SequentialSystem, trace_exact, trace_paraxial
