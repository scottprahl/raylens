# pylint: disable=invalid-name
# pylint: disable=too-many-locals

"""
Useful routines for individual spherical surfaces

    Use like this
        import pyparaxial.surface as surface

    s = surface.Spherical(1, 1.5, 100)
    efl = s.EFL()


Todo:
    lots of testing
    documentation


Scott Prahl
Nov 2019
"""

import numpy as np
import matplotlib.pyplot as plt

class Spherical:
    """
    A class to help to ray-trace spherical surfaces

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    def __init__(self, n_before, n_after, R, vertex=0):
        """
        Args:
            vertex: position of vertex of surface
            R:   radius of the sphere
            mu:  relative index of refraction (n_before/n_after)
        """
        self.vertex = vertex
        self.c = 1/R
        self.R = R
        self.mu = n_before/n_after
        self.n_i = n_before
        self.n_t = n_after

    def __str__(self):
        a = "vertex = %.3f" % (self.vertex)
        b = ", radius = %.3f" % self.R
        c = ", center = %.3f" % (self.vertex+self.R)
        return a + b + c

    def __repr__(self):
        return "Surface(%f,%f,%f,%f)" % (self.vertex, self.R, self.n_i, self.n_t)

    def draw(self):
        """
        Draw representation in the zy-plane
        """
        theta = np.radians(np.linspace(-15, 15, 50))
        if self.R > 0:
            theta += np.pi
        y = abs(self.R)*np.sin(theta)
        z = abs(self.R)*np.cos(theta) + self.vertex + self.R
        plt.plot(z, y, 'k')

    def on_surface(self, x, y, z):
        """
        Return True if (x,y,z) is on surface
        """
        zz = z-self.vertex
        return abs(self.c * (x**2+y**2+zz**2) - 2*zz) < 1e-8

    def normal(self, x, y, z, draw=True):
        """
        Return direction cosines of outward normal to point (x,y,z)
        """
        z0 = self.vertex+self.R  # center of sphere
        RR = abs(self.R)
        u = x/RR
        v = y/RR
        w = (z-z0)/RR
        if draw:
            plt.plot([z0, z], [0, y], 'b:')
        return u, v, w

    def power(self):
        """
        Optical power of spherical lens surface
        args:
            n_i - refractive index of medium from which light hits surface
            n_t - refractive index of medium from which light leaves surface
            R   - radius of curvature of surface [m]
        returns
            optical power of surface [diopters]
        """
        return (self.n_t - self.n_i) / self.R

    def EFL(self):
        """
        Effective focal length of spherical lens surface
        args:
            n_i - refractive index of medium from which light hits surface
            n_t - refractive index of medium from which light leaves surface
            R   - radius of curvature of surface [m]
        returns
            optical power of surface [diopters]
        """
        return 1/self.power()

    def BFL(self):
        """
        Back focal length of a lens surface
        args:
            n_i - refractive index of medium from which light hits surface
            n_t - refractive index of medium from which light leaves surface
            R   - radius of curvature of surface [m]
        returns
            back focal length [m]
        """
        return self.n_t/self.power()

    def FFL(self):
        """
        Front focal length of a lens surface
        args:
            n_i - refractive index of medium from which light hits surface
            n_t - refractive index of medium from which light leaves surface
            R   - radius of curvature of surface [m]
        returns
            front focal length [m]
        """
        return -self.n_i/self.power()

    def image_distance(self, z_object):
        """
        Location of the image of an object created by spherical surface
        args:
            n_i   - refractive index of medium from which light hits surface
            n_t   - refractive index of medium from which light leaves surface
            R     - radius of curvature of surface [m]
            z_object - distance from surface to object [m]
        returns
            image distance from surface [m]
        """
        return self.n_t/(self.n_i/z_object + self.power())

    def object_distance(self, z_image):
        """
        Location of an object needed to create image by spherical surface
        args:
            n_i   - refractive index of medium from which light hits surface
            n_t   - refractive index of medium from which light leaves surface
            R     - radius of curvature of surface [m]
            z_image - distance from surface to object [m]
        returns
            object distance from surface [m]
        """
        return self.n_i/(self.n_t/z_image - self.power())

    def transverse_magnification(self, z_object):
        """
        Magnification of the image by an object created by spherical surface
        args:
            n_i   - refractive index of medium from which light hits surface
            n_t   - refractive index of medium from which light leaves surface
            R     - radius of curvature of surface [m]
            z_object - distance from surface to object [m]
        returns
            image distance from surface [m]
        """
        z_image = self.image_distance(z_object)
        return (z_image/self.n_t)/(z_object/self.n_i)

    def axial_magnification(self, z_object):
        """
        Magnification of the image by an object created by spherical surface
        args:
            n_i   - refractive index of medium from which light hits surface
            n_t   - refractive index of medium from which light leaves surface
            R     - radius of curvature of surface [m]
            z_object - distance from surface to object [m]
        returns
            image distance from surface [m]
        """
        z_image = self.image_distance(z_object)
        return (z_image**2/self.n_t)/(z_object**2/self.n_i)

    def refracted(self, y, u):
        """
        Refracted angle of ray exiting  of the image by an object created by spherical surface
        (assumes principal ray passes through center of surface)
        args:
            n_i      - refractive index of medium from which light hits surface
            n_t      - refractive index of transmitted medium
            R        - radius of curvature of surface          [m]
            u        - incident angle                          [m]
            y        - height ray hits surface                 [m]
        returns
            image distance from surface [m]
        """
        u_prime = self.mu*u - y*self.c*(1-self.mu)
        return u_prime

    def refract_and_move(self, y, u, d):
        """
        Refracted angle of ray exiting  of the image by an object created by spherical surface
        (assumes principal ray passes through center of surface)
        args:
            n_i      - refractive index of medium from which light hits surface
            n_t      - refractive index of transmitted medium
            R        - radius of curvature of surface          [m]
            u        - incident angle                          [m]
            y        - height ray hits surface                 [m]
            d        - distance to move after refraction       [m]
        returns
            image distance from surface [m]
        """
        u_prime = self.mu*u - y*self.c*(1-self.mu)
        y_prime = y + u_prime*d
        return y_prime, u_prime

    def aberrations(self, y_axial, u_axial, y_chief, u_chief):
        """
        Paraxial angle of ray exiting  of the image by an object created by spherical surface
        args:
            n_i      - refractive index of medium from which light hits surface
            n_t      - refractive index of transmitted medium
            R        - radius of curvature of surface          [m]
            y_axial  - axial ray height at surface             [m]
            u_axial  - axial ray angle at surface              [radians]
            y_chief  - chief ray height at surface             [m]
            u_chief  - chief ray angle at surface              [radians]
        returns
            image distance from surface [m]
        """
        invariant = self.n_i * (y_chief*u_axial - y_axial*u_chief)
        u_axial_prime = self.refracted(y_axial, u_axial)
        u_chief_prime = self.refracted(y_chief, u_chief)

        i_axial = self.c * y_axial + u_axial
        i_chief = self.c * y_chief + u_chief

        factor = self.mu*(self.n_t-self.n_i)/(2*invariant)
        B_axial = factor * y_axial * (u_axial_prime + i_axial)
        B_chief = factor * y_chief * (u_chief_prime + i_chief)

        tsc = B_axial * i_axial**2
        cc = B_axial * i_axial*i_chief
        tac = B_axial * i_chief**2
        tpc = (1-self.mu)*self.c*invariant/(2*self.n_i)
        dc = B_chief*i_axial*i_chief+0.5*(u_chief_prime**2-u_chief**2)
        return np.array([tsc, cc, tac, tpc, dc])

class Stop:
    def __init__(self, z, d):
        """
        args:
            z        - position of aperture
            d        - diameter of aperture
        """
        self.z = z
        self.d = d

    def draw(self, text=''):
        """
        Draw the aperture
            text     - a label for the aperture
        returns
            nothing
        """
        bar = 2
        r = abs(self.d/2)
        plt.plot([self.z-bar, self.z+bar], [r, r], color='b')
        plt.plot([self.z-bar, self.z+bar], [-r, -r], color='b')
        plt.plot([self.z, self.z], [r, 5*r], color='b')
        plt.plot([self.z, self.z], [-r, -5*r], color='b')
        plt.text(self.z, -r, text, ha='right', va='top')

class Object:
    def __init__(self, z, h):
        """
        args:
            z        - position of object
            h        - height of object
        """
        self.z = z
        self.h = h

    def draw(self, text='', arrow_size=0.05):
        """
        Draw a vertical arrow with base on the optical axis
        args:
            z          - position of arrow
            h          - height of arrow
            text       - a label for the arrow
            arrow_size - relative size of arrow head
        returns
            nothing
        """
        dh = arrow_size*self.h
        plt.plot([self.z-dh, self.z, self.z+dh], [h-dh, h, h-dh], 'k')
        plt.plot([self.z, self.z], [0, h], color='k')
        if text != '':
            plt.text(self.z, 0, text, ha='center', va='top')
