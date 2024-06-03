"""
Raylens: Simple calculations with spherical surfaces and lenses.

This package provides modules for various types of lens calculations:
- one_surface: Handle single spherical surface calculations.
- thin: Functions for thin lens approximations.
- two_lenses: Combine and analyze two separate lens systems.
- thick: Manage calculations for lenses with significant thickness.
- mirror: Work with spherical mirrors.

More details available at: https://github.com/scottprahl/raylens
"""

__all__ = ['one_surface', 'thin', 'two_lenses', 'thick', 'mirror']

__version__ = '0.4.0'
__author__ = 'Scott Prahl'
__email__ = 'scott.prahl@oit.edu'
__copyright__ = '2020-2024, Scott Prahl'
__license__ = 'MIT'
__url__ = 'https://github.com/scottprahl/raylens'

from . import one_surface
from . import thin
from . import two_lenses
from . import thick
from . import mirror
