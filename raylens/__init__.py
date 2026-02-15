"""
Raylens: Simple calculations with spherical surfaces and lenses.

Primary namespaces:
- paraxial: First-order optics models and formulas.
- exact: Exact direction-cosine ray primitives.
- plotting: Ray-diagram/layout helpers.
- legacy: Deprecated APIs retained for migration.

Core modules are still available directly under ``raylens``.

More details available at: https://github.com/scottprahl/raylens
"""

__all__ = [
    "paraxial",
    "exact",
    "plotting",
    "legacy",
    "SequentialSystem",
    "trace_paraxial",
    "trace_exact",
    "surface",
    "thin",
    "two_lenses",
    "thick",
    "mirror",
]

__version__ = "0.4.0"
__author__ = "Scott Prahl"
__email__ = "scott.prahl@oit.edu"
__copyright__ = "2020-2026, Scott Prahl"
__license__ = "MIT"
__url__ = "https://github.com/scottprahl/raylens"

from . import surface
from . import thin
from . import two_lenses
from . import thick
from . import mirror
from . import paraxial
from . import exact
from . import plotting
from . import legacy
from .sequential import SequentialSystem, trace_exact, trace_paraxial
