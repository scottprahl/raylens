# pylint: disable=invalid-name
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments
# pylint: disable=unused-argument
# pylint: disable=no-self-use
# pylint: disable=too-many-public-methods

"""
Useful routines for a single thin lens.

Use like this::

    import raylens.thin as thin

find the image distance for DCX lens with f=100::

    n = 1.5
    R1 = 100
    R2 = -100
    lens = thin.Lens(1.5, 100, -100)

same thing but now specifying just the focal length::

    f = 100
    lens = thin.Simple(f)

same thing but explicitly specifying the Coddington shape (=0)::

    n = 1.5
    f = 100
    shape = 0
    lens = thin.Shaped(n, f, shape)


Relations between the third-order aberration names:

+--------+--------+--------+--------+---------------------------------------+
|Seidel  | Smith  |  OSLO  |  Wave  |                                       |
+--------+--------+--------+--------+---------------------------------------+
|   S_1  |   TSC  |   SA3  |   W040 | transverse spherical contribution     |
+--------+--------+--------+--------+---------------------------------------+
|   S_2  |    CC  |  CMA3  |   W131 | sagittal coma contribution            |
+--------+--------+--------+--------+---------------------------------------+
|   S_3  |   TAC  |  AST3  |   W222 | transverse astigmatism contribution   |
+--------+--------+--------+--------+---------------------------------------+
|   S_4  |   TPC  |  PTZ3  |  W220? | transverse Petzval contribution       |
+--------+--------+--------+--------+---------------------------------------+
|   S_5  |    DC  |  DIS3  |   W311 | distortion contribution               |
+--------+--------+--------+--------+---------------------------------------+
|        |    SC  |        |        | longitudinal spherical contribution   |
+--------+--------+--------+--------+---------------------------------------+
|        |   3CC  |        |        | tangential coma contribution          |
+--------+--------+--------+--------+---------------------------------------+
|        |    AC  |        |        | longitudinal astigmatism contribution |
+--------+--------+--------+--------+---------------------------------------+
|        |    PC  |        |        | longitudinal Petzval contribution     |
+--------+--------+--------+--------+---------------------------------------+

Todo:

* lots of testing
* documentation
"""

import numpy as np
import matplotlib.patches
import matplotlib.pyplot as plt
import raylens.surface as surface


class Lens:
    """
    A class to do calculations for a thin lens.

    This class does a bunch of stuff
        basic calculations of focal length

    """

    def __init__(self, n_lens, R1, R2, n_before=1, n_after=1, vertex=0, D=25, abbe=65):
        """
        Create a thin lens data object using known radii of curvature.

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
        self.n_lens = n_lens
        self.n_before = n_before
        self.n_after = n_after
        self.D = D
        self.abbe = abbe

    def draw(self, text=''):
        """
        Draw a simple lens.

        Args:
            text:        a label for the lens

        Returns:
            nothing
        """
        z = self.vertex
        f = self.EFL()
        r = self.D/2

        plt.plot([z, z], [-r, r], color='k', lw=3)

        if f < 0:
            plt.scatter([z], [r], color='k', marker=7, s=90)
            plt.scatter([z], [-r], color='k', marker=6, s=90)
        else:
            plt.scatter([z], [r], color='k', marker=10, s=90)
            plt.scatter([z], [-r], color='k', marker=11, s=90)

        if text != '':
            plt.text(z, -r, text, ha='center', va='top')

    def power(self):
        """Effective optical power of a thin lens."""
        phi1 = (self.n_lens - self.n_before)/self.R1
        phi2 = (self.n_after - self.n_lens)/self.R2
        return phi1 + phi2

    def EFL(self):
        """Effective focal length of a thin lens."""
        return 1/self.power()

    def BFL(self):
        """Back focal length of a thin lens."""
        return self.n_after * self.EFL()

    def FFL(self):
        """Front focal length of a thin lens."""
        return -self.n_before * self.EFL()

    def cardinal_points(self):
        """
        Cardinal points relative to vertex of a thin lenses.

        Args:
            f:  focal length of thin lens  [m]

        Returns:
            [Front focal point, front face of lens, first principal plane,
            second principal plane, back face of lens, back focal point]
        """
        return [self.FFL(), 0, 0, 0, 0, self.BFL()]

    def image_distance(self, z_object):
        """
        Image location of an object after passing through a thin lens.

        Args:
            z_object:  object distance from vertex  [m]

        Returns:
            image distance from lens vertex         [m]
        """
        return self.n_after/(self.power() + self.n_before/z_object)

    def object_distance(self, z_image):
        """
        Object location needed for an image to be created by a thin lenses.

        Args:
            z_image:   image distance from vertex   [m]

        Returns:
            object distance from lens vertex        [m]
        """
        return self.n_before/(self.n_after/z_image - self.power())

    def shape(self):
        """Coddington shape factor for a lens."""
        return (1/self.R2+1/self.R1)/(1/self.R1-1/self.R2)

    def position(self, z_object):
        """
        Coddington position factor for a lens (aka conjugate factor).

        Args:
            z_object:  object distance from vertex  [m]
        """
        z_image = self.image_distance(z_object)
        return (1/z_image+1/z_object)/(1/z_object-1/z_image)

    def transverse_magnification(self, z_object):
        """
        Transverse magnification of an object passing through a thin lens.

        Args:
            z_object:  object distance from vertex  [m]

        Returns:
            transverse magnification of image       [-]
        """
        return (self.image_distance(z_object)/self.n_after)/(z_object/self.n_before)

    def longitudinal_magnification(self, z_object):
        """
        Longitudinal magnification of an object passing through a thin lens.

        Args:
            z_object:  object distance from vertex  [m]

        Returns:
            axial magnification of image            [-]
        """
        return self.n_after/self.n_before*self.transverse_magnification(z_object)**2

    def u_k_prime(self, z_object, h):
        """
        Calculate the final slope of the axial ray.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]

        Returns:
            Transverse Spherical Aberration                  [m]
        """
        z_image = self.image_distance(z_object)
        return -h/z_image

    def TSC(self, z_object, h, seidel=False):
        """
        Transverse Spherical Aberration for a thin lens.

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]

        Returns:
            Transverse Spherical Aberration                  [m]
        """
        z_image = self.image_distance(z_object)
        c1 = 1/self.R1
        v = 1/z_object
        c = 1/self.R1-1/self.R2
        G1 = self.n_lens**2*(self.n_lens-1)/2
        G2 = (2*self.n_lens+1)*(self.n_lens-1)/2
        G3 = (3*self.n_lens+1)*(self.n_lens-1)/2
        G4 = (self.n_lens+2)*(self.n_lens-1)/2/self.n_lens
        G5 = 2*(self.n_lens**2-1)/self.n_lens
        G6 = (3*self.n_lens+2)*(self.n_lens-1)/2/self.n_lens
        s1 = G1*c*c*c - G2*c*c*c1 + G3*c*c*v
        s1 += G4*c*c1*c1 - G5*c*c1*v + G6*c*v*v
        tsc = -h**3 * z_image * s1
        if seidel:
            s = -2*(1.0)*self.u_k_prime(z_object, h)
            return s*tsc
        return tsc

    def CC(self, z_object, h, H, seidel=False):
        """
        Sagittal Coma for a thin lens.

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            sagital coma                                     [m]
        """
        v = 1/z_object
        c1 = 1/self.R1
        c = 1/self.R1-1/self.R2
        G5 = (self.n_lens**2-1)/(2*self.n_lens)
        G7 = (2*self.n_lens+1)*(self.n_lens-1)/(2*self.n_lens)
        G8 = self.n_lens*(self.n_lens-1)/2
        total = G5 * c * c1 - G7 * c * v - G8 * c * c
        cc = -H * h**2 * total
        if seidel:
            s = -2*(1.0)*self.u_k_prime(z_object, h)
            return s*cc
        return cc

    def TAC(self, z_object, h, H, seidel=False):
        """
        Transverse Astigmatism for a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            Astigmatism                                      [m]
        """
        phi = self.power()
        tac = phi * H**2 * self.u_k_prime(z_object, h) / 2
        if seidel:
            tac *= -2*(1.0)*self.u_k_prime(z_object, h)
        return tac

    def TPC(self, z_object, h, H, seidel=False):
        """
        Petzval curvature for a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            Petzval curvature                                [m]
        """
        tpc = self.TAC(z_object, h, H)/self.n_lens
        if seidel:
            tpc *= -2*(1.0)*self.u_k_prime(z_object, h)
        return tpc

    def DC(self, z_object, h, H, seidel=False):
        """
        Distortion for a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            Distortion                                       [m]
        """
        return 0

    def SC(self, z_object, h):
        """
        Longitudinal Spherical Aberration for a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]

        Returns:
            Longitudinal Spherical Aberration                [m]
        """
        tsc = self.TSC(z_object, h)
        sc = tsc/(-self.u_k_prime(z_object, h))
        return sc

    def CC3(self, z_object, h, H):
        """
        Tangential Coma for a thin lens.

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            tangential coma                                  [m]
        """
        return 3*self.CC(z_object, h, H)

    def AC(self, z_object, h, H):
        """
        Longitudinal astigmatism for a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            tangential coma                                  [m]
        """
        tac = self.TAC(z_object, h, H)
        tc = tac/(-self.u_k_prime(z_object, h))
        return tc

    def PC(self, z_object, h, H):
        """
        Longitudinal Petzval for a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            tangential coma                                  [m]
        """
        tpc = self.TPC(z_object, h, H)
        tc = tpc/(-self.u_k_prime(z_object, h))
        return tc

    def tangential_curvature(self, z_object, h, H):
        """
        Tangential curvature of a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         distance to axis in image plane       [m]

        Returns:
            Tangential Curvature                             [m]
        """
        ac = self.AC(z_object, h, H)
        pc = self.PC(z_object, h, H)
        z_t = pc + 3 * ac
        return z_t

    def TAchC(self, z_object, h):
        """
        First-order transverse axial color.

        Args:
            z_object:  location of object                    [m]
            h:         height of ray at lens                 [m]
        """
        tachc = h**2*self.power()/(self.abbe * self.u_k_prime(z_object, h))
        return tachc

    def LchC(self, z_object, h):
        """
        First-order longitudinal axial color.

        Args:
            z_object:  location of object                    [m]
            h:         height of ray at lens                 [m]
        """
        return self.TSchC(z_object, h)//(-self.u_k_prime(z_object, h))

    def TchC(self, z_object, h):
        """
        First-order lateral color.

        Args:
            z_object:  location of object                    [m]
            h:         height of ray at lens                 [m]
        """
        return 0

    def TSchC(self, z_object, h):
        """
        Transverse secondary spectrum contribution.

        Args:
            z_object:  location of object                    [m]
            h:         height of ray at lens                 [m]
        """
        P = 1400 * self.abbe
        return P * self.TAchC(z_object, h)

    def SchC(self, z_object, h):
        """
        Longitudinal secondary spectrum contribution.

        Args:
            z_object:  location of object                    [m]
            h:         height of ray at lens                 [m]
        """
        return self.TSchC(z_object, h)//(-self.u_k_prime(z_object, h))

    def natural_stop(self, z_object):
        """
        Natural stop position to eliminate coma in a thin lens.

        Equations from Hopkins 1950 page 103.

        Args:
            z_object:  object distance from vertex           [m]

        Returns:
            Natural stop position                            [m]
        """
        h = 1                    # doesn't affect stop position
        H = 1                    # same, these are just placeholders
        phi = self.power()
        tsc = self.TSC(z_object, h)
        coma = self.CC(z_object, h, H)
        Qp = coma / tsc * h / H

        # axial position assuming the stop is an entrance pupil
        z_stop = Qp/(phi + (1+Qp)/z_object)

        # if axial position is positive, recalculate becase stop is an exit pupil
        if z_stop > 0:
            z_stop = self.image_distance(z_stop)

        return z_stop

    def min_spherical_blur_location(self, z_object, h):
        """
        Return the location for minimum spherical blur.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]

        Returns:
            location of minimum spherical blur               [m]
        """
        efl = self.EFL()
        z_image = self.image_distance(z_object)
        D = 2 * h
        f_number = efl/D
        tsc = self.TSC(z_object, h)
        defocus = 1.5 * tsc * f_number
        return defocus + z_image

    def min_astigmatic_blur_location(self, z_object, h, H):
        """
        Return the location for minimum astigmatic blur.

        This location is halfway between the sagittal focus and
        the tangential focus.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         height of ray in image plane          [m]

        Returns:
            location of minimum astigmatic blur              [m]
        """
        z_image = self.image_distance(z_object)
        tac = self.TAC(z_object, h, H)
        ac = self.AC(z_object, h, H)
        defocus = 0.5 * (tac+ac)
        return defocus + z_image

    def _min_spherical_blur(self, z_object, h):
        """
        Return the minimum spherical blur diameter.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]

        Returns:
            min_blur_diameter                                [m]
        """
        tsc = self.TSC(z_object, h)
        blur = abs(tsc/2)
        return blur

    def _min_chromatic_blur(self, h):
        """
        Return the minimum chromatic blur diameter.

        Args:
            h:         height of ray at lens                 [m]

        Returns:
            min_chromatic_blur_diameter                      [m]
        """
        efl = self.EFL()
        D = 2 * h
        f_number = efl/D
        blur = efl/(2*self.abbe*f_number)
        return abs(blur)

    def _min_comatic_blur(self, z_object, h, H):
        """
        Return the minimum comatic blur diameter.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         height of ray in image plane          [m]

        Returns:
            min_comatic_blur_diameter                        [m]
        """
        return abs(self.CC(z_object, h, H))

    def _min_astigmatic_blur(self, z_object, h, H):
        """
        Return the minimum astigmatic blur diameter.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         height of ray in image plane          [m]

        Returns:
            min_comatic_blur_diameter                        [m]
        """
        return abs(2*self.TAC(z_object, h, H))

    def blurs(self, z_object, h, H):
        """
        Spherical, Chromatic, Comatic, and Astigmatic blur diameters.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         height of ray in image plane          [m]

        Returns:
            min_comatic_blur_diameter                        [m]
        """
        spy_blur = self._min_spherical_blur(z_object, h)
        chr_blur = self._min_chromatic_blur(h)
        com_blur = self._min_comatic_blur(z_object, h, H)
        ast_blur = self._min_astigmatic_blur(z_object, h, H)
        return np.array([spy_blur, chr_blur, com_blur, ast_blur])

    def aberrations(self, z_object, h, H, seidel=False):
        """
        Return the third-order aberrations for a thin lens in air.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         height of ray in image plane          [m]
            seidel:    set to True to get Seidel coefficients

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [m]
        """
        tsc = self.TSC(z_object, h, seidel=seidel)
        cc = self.CC(z_object, h, H, seidel=seidel)
        tac = self.TAC(z_object, h, H, seidel=seidel)
        tpc = self.TPC(z_object, h, H, seidel=seidel)
        dc = self.DC(z_object, h, H, seidel=seidel)
        return np.array([tsc, cc, tac, tpc, dc])

    def aberrations_wity_stop(self, z_object, h, H, z_stop, seidel=False):
        """
        Return the aberrations based on stop position.

        Args:
            z_object:  object distance from vertex           [m]
            h:         height of ray at lens                 [m]
            H:         height of ray in image plane          [m]
            z_stop:    location of stop (relative to lens)   [m]

        Returns:
            stop-shifted Seidel aberration                   [m]
        """
        S1, S2, S3, S4, S5 = self.aberrations(z_object, h, H, seidel=seidel)

        z_image = self.image_distance(z_object)

        if z_stop > 0:
            y_bar = -z_stop/(z_image-z_stop)*H
        else:
            y_bar = -z_stop/z_image*H

        Q = y_bar/h

        S1_star = S1
        S2_star = S2 + Q * S1
        S3_star = S3 + 2 * Q * S2 + Q**2 * S1
        S4_star = S4
        S5_star = S5 + Q*S4 + 3*Q*S3 + 3*Q**2*S2 + Q**3*S1

        return np.array([S1_star, S2_star, S3_star, S4_star, S5_star])

    def nominal_thickness(self, edge=1):
        """
        Return a plausible thickness for a lens.

        The surface curvature and the lens diameter do not determine the
        thickness of the lens.  However, physical constraints on the lens
        require the negative lenses to have at least a millimeter of thickness
        and usually one-tenth of the lens diameter.  Positive lenses should
        have edges that are at least a millimeter thick to prevent chipping.

        Solutions are based on equations in Kingslake, Lens Design Fundamentals,
        section 2.4.3 which has formulas for diameter from thickness.

        Args:
            edge:      minimal thickness or edge thickness           [m]
        """
        if self.EFL() < 0:
            t = self.D/10
            if t < edge:
                t = edge
            return t

        Y = min([self.D/2, abs(0.9*self.R1), abs(0.9*self.R2)])
        temp1 = 2*np.sqrt((self.R1**2 - Y**2)*(self.R2**2 - Y**2))

        if self.R2 < 0 < self.R1:
            temp2 = -np.sqrt(self.R1**2 + self.R2**2 - 2*Y**2 + temp1)
        else:
            temp2 = np.sqrt(self.R1**2 + self.R2**2 - 2*Y**2 - temp1)

        return self.R1 - self.R2 + temp2 + edge

    def polygon(self):
        """
        Create a lens polygon in the zy-plane.

        Returns:
            a polygon to attach to an axis
        """
        N = 15
        pts = np.zeros((2*N+1, 2))

        t = self.nominal_thickness()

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
            pts[N:2*N, 0] = self.vertex + t + abs(self.R2)*(1 - np.cos(theta2))
        else:
            pts[N:2*N, 0] = self.vertex + t - abs(self.R2)*(1 - np.cos(theta2))

        pts[N:2*N, 1] = abs(self.R2)*np.sin(theta2)

        # close polygon
        pts[-1, 0] = pts[0, 0]
        pts[-1, 1] = pts[0, 1]
        return matplotlib.patches.Polygon(pts, True, facecolor='blue', alpha=0.1)

    def paraxial_raytrace(self, z_start, y_start, u_start, z_final):
        """
        Trace ray from a starting point through lens to a final plane.

        Propagate rays through a lens using the paraxial approximation but
        and assuming that any bending takes place in a plane containing the
        lens vertex.

        If more than one ray is traced, then the returned heights are a 2D
        array with each row corresponding to a different ray.

        Args:
            z_start:   starting position on optical axis   [m]
            y_start:   starting height above optical axis  [m]
            u_start:   starting angle                      [m]
            z_final:   ending position on the optical axis [m]

        Returns:
            z, y
        """
        z_lens = self.vertex
        y_lens = y_start + u_start * (z_lens - z_start)

        if not np.isscalar(y_lens) and np.isscalar(y_start):
            y_start = np.full_like(y_lens, y_start)

        s1 = surface.Spherical(self.n_before, self.n_lens, self.R1, vertex=self.vertex)
        u_lens = s1.refract(y_lens, u_start)

        s2 = surface.Spherical(self.n_lens, self.n_after, self.R2, vertex=self.vertex)
        y_final, _ = s2.refract_and_move(y_lens, u_lens, (z_final-z_lens))

        z = np.array([z_start, z_lens, z_final])
        y = np.array([y_start, y_lens, y_final]).T

        return z, y

    def draw_axial_ray(self, z_object, y_object, stop=None, virtual=True, **kwargs):
        """
        Draw a paraxial axial ray from base of object through lens.

        When a stop is present, the ray will be a marginal ray set by the stop.

        *Not tested for objects on the right side of the lens.*

        Args:
            z_object:  object distance from vertex           [m]
            y_object:  object height above optical axis      [m]
            stop:      aperture stop data object
            virtual:   include lines to virtual image
        """
        z_image = self.image_distance(z_object)

        y_lens = self.D/2

        if stop:
            y_stop = stop.D/2
            z_stop = stop.vertex - self.vertex
            if z_object < z_stop < self.vertex:
                y_lens = y_stop * z_object/(z_object-z_stop)
            if self.vertex < z_stop < z_image:
                y_lens = y_stop * z_image/(z_image-z_stop)

        if z_image > 0:
            z = np.array([z_object, 0, z_image]) + self.vertex
            plt.plot(z, [0, y_lens, 0], **kwargs)
            return

        z = np.array([z_object, 0, -z_image]) + self.vertex
        plt.plot(z, [0, y_lens, 2*y_lens], **kwargs)
        if virtual:
            plt.plot([self.vertex, z_image+self.vertex], [y_lens, 0],
                     **kwargs, linestyle=':')

    def draw_principal_ray(self, z_object, y_object, stop=None, virtual=True, **kwargs):
        """
        Draw a paraxial principal ray from top of object through lens.

        Args:
            z_object:  object distance from vertex           [m]
            y_object:  object height above optical axis      [m]
            stop:      aperture stop data object
            virtual:   include lines to virtual image
        """
        z_image = self.image_distance(z_object)
        y_image = y_object * z_image/z_object

        y_lens = 0

        if stop:
            z_stop = stop.vertex - self.vertex
            if z_object < z_stop < 0:
                y_lens = -y_object * z_stop/(z_object-z_stop)
            if 0 < z_stop < z_image:
                y_lens = -y_image * z_stop/(z_image-z_stop)

        if z_image > 0:
            z = np.array([z_object, 0, z_image]) + self.vertex
            plt.plot(z, [y_object, y_lens, y_image], **kwargs)
            return

        z = np.array([z_object, 0, -z_image]) + self.vertex
        plt.plot(z, [y_object, y_lens, -y_image+2*y_lens], **kwargs)
        if virtual:
            plt.plot([self.vertex, z_image+self.vertex], [y_lens, y_image],
                     **kwargs, linestyle=':')

    def draw_horizontal_ray(self, z_object, y_object, stop=None, virtual=True, **kwargs):
        """
        Draw a paraxial horizontal ray from top of object through lens.

        Args:
            z_object:  object distance from vertex           [m]
            y_object:  object height above optical axis      [m]
            stop:      aperture stop data object
            virtual:   include lines to virtual image
        """
        z_image = self.image_distance(z_object)
        y_image = y_object * z_image/z_object

        if z_image > 0:
            z = np.array([z_object, 0, z_image]) + self.vertex
            plt.plot(z, [y_object, y_object, y_image], **kwargs)
            return

        z = np.array([z_object, 0, -z_image]) + self.vertex
        plt.plot(z, [y_object, y_object, 2*y_object-y_image], **kwargs)
        if not virtual:
            return

        if self.EFL() > 0:
            plt.plot([self.vertex, z_image+self.vertex], [y_object, y_image],
                     **kwargs, linestyle=':')
        else:
            plt.plot([self.vertex, self.EFL()+self.vertex], [y_object, 0],
                     **kwargs, linestyle=':')

    def draw_system(self, z_object, y_object, stop=None, virtual=True, rays=True, arrows=True):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
            z_object:  object distance from vertex           [m]
            y_object:  object height above optical axis      [m]
            stop:      aperture stop data object
            virtual:   include lines to virtual image
            rays:      include rays in drawing
        """
        _, ax = plt.subplots()

        if arrows:
            self.draw()
        else:
            p = self.polygon()
            ax.add_patch(p)

        obj = surface.Object(z_object+self.vertex, y_object)
        obj.draw()

        if stop:
            stop.draw()

        if rays:
            z_image = self.image_distance(z_object)
            y_image = y_object * z_image/z_object
            img = surface.Object(z_image+self.vertex, y_image)
            img.draw()

            self.draw_axial_ray(z_object, y_object, stop,
                                virtual=virtual, color='red')
            self.draw_horizontal_ray(
                z_object, y_object, stop, virtual=virtual, color='blue')
            self.draw_principal_ray(
                z_object, y_object, stop, virtual=virtual, color='blue')

        plt.plot([self.EFL()+self.vertex], [0],
                 'o', color='black', markersize=6)

        plt.axhline(0, color='black', linestyle='-.')
        plt.xlabel("Position along Optical Axis [mm]")
        plt.ylabel("Height above Optical Axis [mm]")
        plt.title("z$_{object}$=%.0fmm, f=%.0fmm" % (z_object, self.EFL()))


class Simple(Lens):
    """Create a new thin lens with focal length."""

    def __init__(self, f, vertex=0):
        """
        Create a thin lens with focal length f.

        Args:
            f:         focal length of lens                  [m]
            vertex:    location of lens on optical axis      [m]

        Returns:
            Lens object
        """
        super().__init__(1.5, f, -f, vertex=vertex)


class Shaped(Lens):
    """Create a new thin lens with specific Coddington shape factor."""

    def __init__(self, n_lens, f, shape, vertex=0):
        """
        Create a thin lens with specific focal length and shape.

        Args:
            n_lens:    index of refraction of lens           [-]
            f:         focal length of lens                  [m]
            z_object:  object distance from lens vertex      [m]
            vertex:    location of lens on optical axis      [m]

        Returns:
            Lens object
        """
        alpha = 2*f*(n_lens-1)
        R1 = alpha/(shape+1) if shape != -1 else np.inf
        R2 = alpha/(shape-1) if shape != 1 else np.inf
        super().__init__(n_lens, R1, R2, vertex=vertex)


class ComaFree(Lens):
    """Create a coma-free thin lens."""

    def __init__(self, n_lens, f, z_object, vertex=0):
        """
        Create a coma-free thin lens with for a specific object distance.

        Args:
            n_lens:    index of refraction of lens           [-]
            f:         focal length of lens                  [m]
            z_object:  object distance from lens vertex      [m]
            vertex:    location of lens on optical axis      [m]

        Returns:
            lens shape that eliminates coma            [-]
        """
        lens = Simple(f)
        p = lens.position(z_object)
        G = (2*n_lens+1)/(4*n_lens)
        W = (n_lens+1)/(4*n_lens*(n_lens-1))
        shape = -G/W * p
        alpha = 2*f*(n_lens-1)
        R1 = alpha/(shape+1) if shape != -1 else np.inf
        R2 = alpha/(shape-1) if shape != 1 else np.inf
        super().__init__(n_lens, R1, R2, vertex=vertex)


class MinSpherical(Lens):
    """Create a thin lens with minimal spherical aberration."""

    def __init__(self, n_lens, f, z_object, vertex=0):
        """
        Create a thin lens with minimal spherical aberration.

        Args:
            n_lens:    index of refraction of lens           [-]
            f:         focal length of lens                  [m]
            z_object:  object distance from lens vertex      [m]
            vertex:    location of lens on optical axis      [m]

        Returns:
            Lens object that minimizes spherical aberrations
        """
        lens = Simple(f)
        p = lens.position(z_object)
        shape = -2*(n_lens**2-1)*p/(n_lens+2)
        alpha = 2*f*(n_lens-1)
        R1 = alpha/(shape+1) if shape != -1 else np.inf
        R2 = alpha/(shape-1) if shape != 1 else np.inf
        super().__init__(n_lens, R1, R2, vertex=vertex)


class Aplanatic(Lens):
    """
    Create an aplanatic thin lens.

    An aplanatic thin lens has no spherical or comatic aberrations
    (Mahajan, Optical Imaging and Aberrations, Vol 1, section 5.10.5).

    Note that the index of refraction is no longer a free parameter, but is
    determined by the choice of f and z_object.
    """

    def __init__(self, f, z_object, vertex=0):
        """
        Initialize an aplanatic thin lens.

        Args:
            f:         focal length of lens                  [m]
            z_object:  object distance from lens vertex      [m]
            vertex:    location of lens on optical axis      [m]

        Returns:
            thin lens object that minimizes spherical and comatic
        """
        lens = Simple(f)
        z_image = lens.image_distance(z_object)

        if lens.position(z_object) > 0:
            n_lens = f/(z_object+f)
            R1 = z_object
            R2 = z_image/(n_lens+1)
        else:
            n_lens = 1 + z_object/f
            R1 = z_object/(n_lens+1)
            R2 = z_image

        super().__init__(n_lens, R1, R2, vertex=vertex)
