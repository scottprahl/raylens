"""Legacy 3D ray-tracing helpers for spherical optical surfaces."""

import numpy as np
import matplotlib.pyplot as plt


class Ray:
    """A 3D ray specified by a starting point and a set of direction cosines."""

    def __init__(self, xyz=(0, 0, 0), uvw=(0, 0, 1)):
        """Initialize a ray.

        Args:
            xyz (tuple[float, float, float]): Starting point coordinates.
            uvw (tuple[float, float, float]): Direction cosines.
        """
        self.xyz = np.array(xyz)
        self.uvw = np.array(uvw)

    def __str__(self):
        """Return a compact string representation of the ray."""
        a = "xyz=[%.3f,%.3f,%.3f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "uvw=[%.3f,%.3f,%.3f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        length = np.dot(self.uvw, self.uvw)
        return a + ", " + b + " norm=%.4f" % length

    def __repr__(self):
        """Return a constructor-style representation of the ray."""
        a = "[%f,%f,%f]" % (self.xyz[0], self.xyz[1], self.xyz[2])
        b = "[%f,%f,%f]" % (self.uvw[0], self.uvw[1], self.uvw[2])
        return "Ray(" + a + ", " + b + ")"

    def move(self, d, draw=False):
        """Spencer and Murty equation 5.

        Args:
            d (float): Distance to propagate along the ray direction.
            draw (bool): If True, draw the operation in the current plot.
        """
        dest = self.xyz + d * self.uvw
        if draw:  # vertical is y and horizontal is z
            plt.plot([self.xyz[2], dest[2]], [self.xyz[1], dest[1]], "b")
        self.xyz = dest

    def move_and_refract(self, surface, t, draw=False):
        """Move ray to surface and refract at that surface.

        Feder equations 1-9.

        Args:
            surface (SphericalSurface): Surface model used for refraction.
            t (float): Axial offset for the destination surface.
            draw (bool): If True, draw the operation in the current plot.
        """
        w = self.uvw[2]
        z = self.xyz[2]
        e = t * w - np.dot(self.uvw, self.xyz)
        M1z = z + e * w - t
        M12 = np.dot(self.xyz, self.xyz) - e**2 + t**2 - 2 * t * z
        xi1 = np.sqrt(w**2 - surface.c * (surface.c * M12 - 2 * M1z))
        L = e + (surface.c * M12 - 2 * M1z) / (z + xi1)
        dest = self.xyz + L * self.uvw
        dest[2] -= t

        if draw:  # vertical is y and horizontal is z
            plt.plot([self.xyz[2], dest[2]], [self.xyz[1], dest[1]], "b")
        self.xyz = dest

        xi1_prime = np.sqrt(1 - surface.mu**2 * (1 - xi1**2))
        g1 = xi1_prime - surface.mu * xi1
        self.uvw = surface.mu * self.uvw - g1 * surface.c * self.xyz
        self.uvw[2] -= g1


class SphericalSurface:
    """
    A class to help to ray-trace spherical surfaces.

    A sphere is defined by the equation:

        (x-x0)**2 + (y-y0)**2 + (z-z0)**2 = R**2

    where (x0,y0,z0) is the center of the sphere and R is the radius
    """

    def __init__(self, vertex, R=1.0, mu=1.0):
        """Initialize a spherical surface.

        Args:
            vertex (float): Surface vertex location on the optical axis.
            R (float): Radius of curvature of the sphere.
            mu (float): Relative refractive-index ratio ``n_exit / n_enter``.
        """
        self.vertex = vertex
        self.c = 1 / R
        self.R = R
        self.mu = mu

    def __str__(self):
        """Return a compact string summary of the spherical surface."""
        a = "vertex=%.3f" % (self.vertex)
        b = ", radius = %f" % self.R
        return a + b

    def __repr__(self):
        """Return a constructor-style representation of the surface."""
        a = "%f" % (self.vertex)
        return "SphericalSurface(" + a + ", %f" % self.R + ")"

    def draw(self):
        """Draw representation in the zy-plane."""
        theta = np.radians(np.linspace(-10, 10, 50))
        if self.R > 0:
            theta += np.pi
        RR = abs(self.R)
        y = RR * np.sin(theta)
        z = RR * np.cos(theta) + self.vertex - RR
        plt.plot(z, y, "k")


def trace_ray(z_object, n, R1, R2, t, h):
    """Trace a marginal ray through a two-surface lens model.

    Args:
        z_object (float): Axial position of the object point.
        n (float): Lens refractive index.
        R1 (float): Radius of curvature of the front surface.
        R2 (float): Radius of curvature of the back surface.
        t (float): Center thickness between surfaces.
        h (float): Ray height at the first surface.
    """
    w = np.cos(np.arctan(h / z_object))
    Ray(xyz=(0, 0, z_object), uvw=(0, 0, w))
    surface1 = SphericalSurface(vertex=0, R=R1, mu=n)
    surface2 = SphericalSurface(vertex=t, R=R2, mu=1 / n)

    surface1.draw()
    surface2.draw()
    plt.show()


#    ray.move_to_surface(surface1)
#    ray.bend_at_surface(surface1)
#    ray.move_to_surface(surface2)
#    ray.bend_at_surface(surface2)
#    plt.show()
