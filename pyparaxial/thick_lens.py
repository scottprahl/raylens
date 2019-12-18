# pylint: disable=invalid-name
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=unused-argument
# pylint: disable=no-self-use
# pylint: disable=too-many-public-methods

"""
Useful routines for a single thin lens

    Use like this
        import pyparaxial.thiself.n_lens as thin

Relations between the third-order aberration names:

Seidel   Smith    OSLO
   S_1     TSC     SA3   W040   transverse spherical contribution
   S_2      CC    CMA3   W131   sagittal coma contribution
   S_3     TAC    AST3   W222   transverse astigmatism contribution
   S_4     TPC    PTZ3   W220?  transverse Petzval contribution
   S_5      DC    DIS3   W311   distortion contribution

            SC           longitudinal spherical contribution
           3CC           tangential coma contribution
            AC           longitudinal astigmatism contribution
            PC           longitudinal Petzval contribution

Relation
Todo:
    lots of testing
    documentation

Scott Prahl
Dec 2019
"""


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import pyparaxial.surface as surface
import pyparaxial.ray as ray


class Lens:
    """
    A class to do calculations for a paraxial thick lens
    """

    def __init__(self, n_lens, R1, R2, t, n_before=1, n_after=1, vertex=0, D=25):
        """
        Args:
            n_lens:   index of refraction of thin lens               [-]
            R1:       radius curvature of front surface              [m]
            R2:       radius curvature of back surface               [m]
            n_before: index of refraction of medium in front of lens [-]
            n_after:  index of refraction of medium behind lens      [-]
            vertex:   location of thin lens on optical axis          [m]
            D:        diameter of lens                               [m]
        """
        self.vertex = vertex
        self.R1 = R1
        self.R2 = R2
        self.t = t
        self.n_lens = n_lens
        self.n_before = n_before
        self.n_after = n_after
        self.D = D

    def power(self):
        """Effective power of a thick lens [diopters]."""
        
        phi1 = (self.n_lens - self.n_before)/self.R1
        phi2 = (self.n_after - self.n_lens)/self.R2
        return phi1 + phi2 - self.t*phi1*phi2/self.n_lens

    def EFL(self):
        """Effective focal length of a thick lens [m]."""
        
        return 1/self.power()

    def BFL(self):
        """Back focal length of a thick lens [m]."""
        
        phi = self.power()
        phi1 = (self.n_lens - self.n_before)/self.R1
        return (1-self.t*phi1*self.n_after/self.n_lens)/phi

    def FFL(self):
        """Front focal length of a thick lens [m]."""
        
        phi = self.power()
        phi2 = (self.n_after - self.n_lens)/self.R2
        return (self.t*phi2*self.n_before/self.n_lens-1)/phi

    def hiatus(self):
        """Hiatus or distance between principal planes [m]."""
        
        phi = self.power()
        phi1 = (self.n_lens - self.n_before)/self.R1
        phi2 = (self.n_after - self.n_lens)/self.R2
        delta_star = -self.t*self.n_after/self.n_lens*phi1/phi
        delta = self.t*self.n_before/self.n_lens*phi2/phi
        return self.t-delta+delta_star

    def cardinal_points(self):
        """
        Cardinal points relative to front vertex of thick lens.

        Returns:
            [Front focal point, front face of lens, first principal plane,
            second principal plane, back face of lens, back focal point]
        """
        efl = self.EFL()
        bfl = self.BFL()
        ffl = self.FFL()
        sep = self.hiatus()
        pts = np.array([ffl, 0, ffl+efl, ffl+efl+sep, self.t, self.t+bfl])
        return pts + self.vertex

    def image_distance(self, z_object):
        """
        Image location of an object passing through a thick lens.
        
        Args:
            z_object - location of object [m]

        Returns:
            image position [m]
        """
        ffl, vertex, pp1, pp2, back, bfl = self.cardinal_points()
        z = z_object - (pp1 - vertex)
        z_prime = self.n_after/(self.n_before/z + self.power())
        z_image = z_prime + (pp2 - pp1)
        return z_image

    def object_distance(self, z_image):
        """
        Object location of an image created with a thick lens
        UNTESTED!!!!
        Args:
            n_lens   - index of refraction of lens
            R1       - radius of curvature of first surface [m]
            R2       - radius of curvature of second surface [m]
            z_image  - location of image [m]
            t        - thickness of lens at center [m]
            n_before - index of refraction before lens
            n_after  - index of refraction after lens
        Returns:
            object position [m]
        """
        phi = self.power()
        z_object = self.n_before/(self.n_after/z_image - phi)
        return z_object

    def transverse_magnification(self, z_object):
        """
        Transverse magnification of an object passing through a thick lens
        Args:
            z_object- location of object [m]
        Returns:
            transverse magnification of image [m]
        """
        z_image = self.image_distance(z_object)
        return (z_image/self.n_after)/(z_object/self.n_before)

    def axial_magnification(self, z_object):
        """
        Transverse magnification of an object passing through a thick lens
        Args:
            n_lens  - index of refraction of lens
            R1      - radius of curvature of first surface [m]
            R2      - radius of curvature of second surface [m]
            z_object- location of object [m]
            t       - thickness of lens at center [m]
            n_env   - index of refraction of environment
        Returns:
            transverse magnification of image [m]
        """
        z_image = self.image_distance(z_object)
        return z_image**2/z_object**2

    def front_surface(self):
        """
        Surface object for the front surface
        """
        s = surface.Spherical(self.n_before, self.n_lens, self.R1, self.vertex)
        return s

    def back_surface(self):
        """
        Surface object for the back surface
        """
        s = surface.Spherical(self.n_lens, self.n_after, self.R2, self.vertex+self.t)
        return s

    def lens_polygon(self):
        """
        Create a lens polygon in the zy-plane
        Returns:
            a polygon to attach to an axis
        """
        N = 15
        pts = np.zeros((2*N+1, 2))

        # front face
        max_theta = abs(np.arcsin(self.D/2/self.R1))
        theta1 = np.linspace(-max_theta, max_theta, N)

        if self.R1 > 0:
            pts[0:N, 0] = self.vertex + abs(self.R1)*(1 - np.cos(theta1))
        else:
            pts[0:N, 0] = self.vertex - abs(self.R1)*(1 - np.cos(theta1))

        pts[0:N, 1] = abs(self.R1)*np.sin(theta1)

        # back face
        max_theta = abs(np.arcsin(self.D/2/self.R2))
        theta2 = np.linspace(max_theta, -max_theta, N)

        if self.R2 > 0:
            pts[N:2*N, 0] = self.vertex + self.t + \
                abs(self.R2)*(1 - np.cos(theta2))
        else:
            pts[N:2*N, 0] = self.vertex + self.t - \
                abs(self.R2)*(1 - np.cos(theta2))

        pts[N:2*N, 1] = abs(self.R2)*np.sin(theta2)

        # close polygon
        pts[-1, 0] = pts[0, 0]
        pts[-1, 1] = pts[0, 1]
        return Polygon(pts, True, facecolor='blue', alpha=0.1)

    def draw_system(self, z_object, h_object, stop=None, virtual=True, rays=True):
        """
        Draw a ray trace for a lens with diameter D located at z=0
        Args:
            z_object   - position of object
            h_object   - height of object
            stop   - aperture object
            virtual    - include lines to virtual image
            rays       - include rays in drawing
        Returns:
            nothing
        """

        fig, ax = plt.subplots()
        p = self.lens_polygon()
        ax.add_patch(p)

        obj = surface.Object(z_object, h_object)
        obj.draw()

        if stop:
            stop.draw()

        if rays:
            z_image = self.image_distance(z_object)
            s1 = self.front_surface()
            s2 = self.back_surface()

            # axial ray
            r = ray.Paraxial(z_object, 0, self.D/2/z_object)
            r.move_and_bend(s1, s1.vertex-z_object)
            r.move_and_bend(s2, self.t)
            r.move_to_plane(z_image - s2.vertex)

            # principal ray
            r = ray.Paraxial(z_object, h_object, -h_object/z_object)
            r.move_and_bend(s1, s1.vertex-z_object)
            r.move_and_bend(s2, self.t)
            r.move_to_plane(z_image - s2.vertex)

            # object ray
            r = ray.Paraxial(z_object, h_object, 0)
            r.move_and_bend(s1, s1.vertex-z_object)
            r.move_and_bend(s2, self.t)
            r.move_to_plane(z_image - s2.vertex)

            h_image = h_object * z_image/z_object
            img = surface.Object(z_image, h_image)
            img.draw()

        ffl = self.FFL()
        bfl = self.BFL()
        plt.plot([ffl, bfl], [0, 0], 'o', color='black', markersize=6)
        plt.axhline(0, color='black', linestyle='-.')

class ComaFree(Lens):
    """
    Convenience class to create a coma-free thin lens
    """
    def __init__(self, n_lens, f, t, z_object):
        """
        New thick lens with no coma for a specific object distance
        args:
            n_lens   - index of refraction of lens     [-]
            f        - focal length of thin lens       [m]
            z_object - location of object              [m]
        returns:
            lens shape that eliminates coma            [-]
        """
        z_image = 1/(1/z_object+1/f)
        p = (1/z_image+1/z_object)/(1/z_object-1/z_image)
        G = (2*n_lens+1)/(4*n_lens)
        W = (n_lens+1)/(4*n_lens*(n_lens-1))
        shape = -G/W * p
        alpha = 2*f*(n_lens-1)
        R1 = alpha/(shape+1) if shape != -1 else np.inf

        denom = n_lens*(2*n_lens+1)-2*(n_lens+2)
        if denom == 0:
            R2 = np.inf
        else:
            R2 = (n_lens-1)*(2*(n_lens+2)*f-(2*n_lens+1)*t)/denom
        super().__init__(n_lens, R1, R2, t)


class MinSpherical(Lens):
    """
    Convenience class to create a new thick lens with minimal
    spherical aberration (Riedl 2009, eqn 4.5)
    """
    def __init__(self, n_lens, f, t, z_object):
        """
        News thin lens that minimizes spherical aberration
        args:
            n_lens   - index of refraction of lens     [-]
            f        - focal length of thin lens       [m]
            z_object - location of object              [m]
        returns:
            lens shape that minimizes TSC              [-]
        """
        z_image = 1/(1/z_object+1/f)
        p = (1/z_image+1/z_object)/(1/z_object-1/z_image)
        shape = -2*(n_lens**2-1)*p/(n_lens+2)
        alpha = 2*f*(n_lens-1)
        R1 = alpha/(shape+1) if shape != -1 else np.inf

        denom = n_lens*(2*n_lens+1)-2*(n_lens+2)
        if denom == 0:
            R2 = np.inf
        else:
            R2 = (n_lens-1)*(2*(n_lens+2)*f-(2*n_lens+1)*t)/denom
        super().__init__(n_lens, R1, R2, t)

class Aplanatic(Lens):
    """
    Convenience class to create a new aplanatic thin lens with no
    spherical or comatic aberrations (Mahajan 5.10.5).  Note that
    the index of refraction is no longer a free parameter, but is
    determined by the choice of f and z_object.
    """
    def __init__(self, f, z_object, t):
        """
        News thin lens that minimizes transverse spherical aberration
        args:
            f        - focal length of thin lens       [m]
            z_object - location of object              [m]
        returns:
            lens object that minimizes spherical and comatic
        """
        if z_object * f < 0:
            n_lens = f/(z_object+f)
            R1 = -(n_lens-1)/n_lens *f
            R2 = (n_lens-1) * (f + t)/(1 + n_lens)
        else:
            n_lens = (z_object+f)/f
            R1 = (n_lens-1)/(n_lens+1)*f
            R2 = (n_lens-1) * (f + t - t/n_lens)/n_lens
        super().__init__(n_lens, R1, R2)
