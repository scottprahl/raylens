# pylint: disable=invalid-name
# pylint: disable=too-many-locals

"""
Useful routines for individual spherical surfaces

    Use like this
        import pyparaxial.ray as ray

    r = ray.Paraxial(1, 1.5, 100)
    efl = s.EFL()


Todo:
    lots of testing
    documentation

Scott Prahl
Dec 2019
"""

import numpy as np
import matplotlib.pyplot as plt

class Paraxial():
    """
    A 2D ray specified by a starting point (z,y) and paraxial anglew
    """

    def __init__(self, z, y, u):
        """
        Args:
            z: position along optical axis   [m]
            y: height above optical axis     [m]
            u: paraxial angle                [radians]
        """
        self.z = z
        self.y = y
        self.u = u

    def __str__(self):
        return "z=%.2f y=%.2f u=%.4f" % (self.y, self.z, self.u)

    def __repr__(self):
        return "ParaxialRay(%f,%f,%f)" % (self.z, self.y, self.u)

    def move_to_plane(self, t, draw=True):
        """
        Move ray to new coordinate along optical axis
        Args:
            t:    distance to move along optical axis   [m]
            draw: boolean if drawing is desired         [True]
        """
        yp = self.y - t * self.u
        zp = self.z + t

        if draw:
            plt.plot([self.z, zp], [self.y, yp])

        self.y = yp
        self.z = zp

    def move_and_bend(self, surface, t, draw=True):
        """
        Move ray to surface and refract at that surface
        Feder section A (complicated because we use direction cosines)
        Args:
            surface: Surface object
            t:       distance to move along optical axis   [m]
            draw:    boolean if drawing is desired         [True]
        """
        self.move_to_plane(t, draw=draw)

        up = surface.c * (1 - surface.mu) * self.y + surface.mu * self.u

        self.u = up

class Exact:
    """
    A 3D ray specified by a starting point and a set of direction cosines
    """

    def __init__(self, xyz, uvw):
        """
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
        a = "xyz=[%.3f,%.3f,%.3f]" % (self.x, self.y, self.z)
        b = "uvw=[%.3f,%.3f,%.3f]" % (self.u, self.v, self.w)
        length = np.sqrt(self.u**2 + self.v**2 + self.w**2)
        return a + ", " + b + " norm=%.4f" % length

    def __repr__(self):
        a = "[%f,%f,%f]" % (self.x, self.y, self.z)
        b = "[%f,%f,%f]" % (self.u, self.v, self.w)
        return "ExactRay(" + a + ", " + b + ")"

    def move_to_plane(self, t, draw=True):
        """
        Move ray to new coordinate along optical axis
        Args:
            t:    distance to move along optical axis   [m]
            draw: boolean if drawing is desired         [True]
        """
        L = 2*t/self.w

        xp = self.x + L * self.u
        yp = self.y + L * self.v
        zp = self.z + t

        if draw:
            plt.plot([self.z, zp], [self.y, yp])

        self.x = xp
        self.y = yp
        self.z = zp

    def move_and_bend(self, surface, t, draw=True):
        """
        Move ray to surface and refract at that surface
        1951 Feder paper (equations 1-9)
        Args:
            surface: Surface object
            t:       distance to move along optical axis   [m]
            draw:    boolean if drawing is desired         [True]
        """

        original_z = self.z
        self.z -= surface.vertex + t

        e = -self.u*self.x - self.v*self.y - self.w*self.z
        M1z = self.z + e*self.w
        M12 = self.x**2+self.y**2+self.z**2-e**2

        E1 = np.sqrt(self.w**2-surface.c*(surface.c*M12-2*M1z))
        L = e + (surface.c*M12-2*M1z)/(self.w+E1)

        xp = self.x + L * self.u
        yp = self.y + L * self.v
        zp = self.z + L * self.w

        E1p = np.sqrt(1-surface.mu**2*(1-E1**2))
        g1 = E1p - surface.mu * E1
        self.u = surface.mu * self.u - g1 * surface.c * xp
        self.v = surface.mu * self.v - g1 * surface.c * yp
        self.w = surface.mu * self.w - g1 * surface.c * zp + g1

        zp += surface.vertex
        if draw:
            plt.plot([original_z, zp], [self.y, yp])

        self.x = xp
        self.y = yp
        self.z = zp
