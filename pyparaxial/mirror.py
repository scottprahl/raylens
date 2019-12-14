# pylint: disable=invalid-name
# pylint: disable=line-too-long
"""
Useful routines for mirror surfaces

    Use like this
        import pyparaxial.mirror as mirror

Todo:
    lots of testing
    documentation


Scott Prahl
Nov 2019
"""

import pyparaxial.surface as surface

class Spherical(surface.Spherical):
    """
    A class to help to ray-trace spherical surfaces

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    def __init__(self, R, n_env=1, vertex=0):
        """
        Args:
            vertex: position of vertex of surface
            R:   radius of the sphere
            n_env:  index of refraction (n_before/n_after)
        """
        surface.Spherical.__init__(self, n_env, -n_env, R, vertex=vertex)

    def __str__(self):
        a = "vertex = %.3f" % (self.vertex)
        b = ", radius = %.3f" % self.R
        c = ", center = %.3f" % (self.vertex+self.R)
        return a + b + c

    def __repr__(self):
        return "Spherical(%f,n_env=%f,vertex=%f)" % (self.R, self.n_i, self.vertex)
