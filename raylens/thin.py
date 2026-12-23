"""
Paraxial thin-lens models with third-order aberration utilities.

This module centers on `Lens`, a two-surface thin-lens model that provides
first-order imaging relationships together with Seidel/Smith third-order
aberration terms. It also includes convenience constructors for common design
constraints:

- `Simple`: create from focal length
- `Shaped`: create from focal length and Coddington shape factor
- `ComaFree`, `MinSpherical`, `Aplanatic`: create from aberration targets

In addition to optical properties (power, focal lengths, conjugates,
magnification), the module supports drawing helpers through `raylens.layout`.

Aberration naming used here:
    - Seidel S1..S5 correspond to Smith TSC, CC, TAC, TPC, DC.
    - Convenience longitudinal forms include SC, 3CC, AC, and PC.

Conventions:
    - Distances are relative to the lens vertex and should use one consistent
      unit (this module is commonly used with mm).
    - Angles are paraxial/small-angle radians.
    - Positive/negative radii follow the package spherical-surface convention.

Examples:
    Create a lens from radii and compute image position::

        from raylens import thin

        lens = thin.Lens(n_lens=1.50, R1=100.0, R2=-100.0, vertex=0.0)
        print(lens.EFL(), lens.image_distance(-250.0))

    Create directly from focal length::

        lens = thin.Simple(f=100.0, vertex=0.0)
        print(lens.transverse_magnification(-300.0))

    Compute third-order aberrations at one field point::

        z_object = -300.0
        h_lens = 10.0
        H = 5.0
        smith = lens.aberrations(z_object, h_lens, H, seidel=False)
        seidel = lens.aberrations(z_object, h_lens, H, seidel=True)
        print(smith, seidel)
"""

import numpy as np
import matplotlib.pyplot as plt
from raylens import surface, layout


class Lens:
    """
    A class to do calculations for a thin lens.

    This class does a bunch of stuff
        basic calculations of focal length

    """

    def __init__(
        self,
        n_lens,
        R1,
        R2,
        n_before=1,
        n_after=1,
        vertex=0,
        D=None,
        abbe=65,
        auto_half_angle_deg=15.0,
    ):
        """Create a thin lens data object using known radii of curvature.

        Args:
            n_lens:   index of refraction of thin lens               [-]
            R1:       radius curvature of front surface              [mm]
            R2:       radius curvature of back surface               [mm]
            n_before: index of refraction of medium in front of lens [-]
            n_after:  index of refraction of medium behind lens      [-]
            vertex:   location of thin lens on optical axis          [mm]
            D:        diameter of lens [mm]. If None, an automatic
                      diameter is chosen from curvature and
                      ``auto_half_angle_deg``.

            abbe (Any): Abbe number for chromatic-aberration models.
            auto_half_angle_deg (float): Half-angle used for automatic
                      diameter when ``D`` is None.
        """
        self.vertex = vertex
        self.R1 = R1
        self.R2 = R2
        self.n_lens = n_lens
        self.n_before = n_before
        self.n_after = n_after
        self.auto_half_angle_deg = auto_half_angle_deg
        if self.auto_half_angle_deg <= 0 or self.auto_half_angle_deg >= 90:
            raise ValueError("auto_half_angle_deg must be between 0 and 90 degrees")

        self.D = self._resolve_diameter(D)
        self.abbe = abbe
        self.t = 0

    def _finite_radii(self):
        """Return finite spherical radii magnitudes used for aperture limits."""
        radii = []
        for radius in (self.R1, self.R2):
            if np.isfinite(radius):
                r = abs(radius)
                if r > 0:
                    radii.append(r)
        return radii

    def _auto_semi_diameter(self):
        """Return automatic semi-diameter from curvature or a legacy fallback."""
        radii = self._finite_radii()
        if radii:
            theta = np.radians(self.auto_half_angle_deg)
            return min(radii) * np.sin(theta)
        return 12.7

    def _resolve_diameter(self, D):
        """Return validated explicit diameter or automatic default."""
        if D is None:
            return 2 * self._auto_semi_diameter()

        if D <= 0:
            raise ValueError("D must be positive")

        semi = abs(D) / 2
        for r in self._finite_radii():
            if semi >= r:
                raise ValueError("D must be smaller than 2*min(abs(R1), abs(R2)) for finite radii")
        return D

    def draw(self, axis, text=""):
        """Draw a simple lens.

        Args:
            axis (matplotlib.axes.Axes | None): Matplotlib axis to draw on. Uses current axis when None.
            text (str): Optional label for the lens.
        """
        z = self.vertex
        f = self.EFL()
        r = self.D / 2

        axis.plot([z, z], [-r, r], color="k", lw=3)

        if f < 0:
            axis.scatter([z], [r], color="k", marker=7, s=90)
            axis.scatter([z], [-r], color="k", marker=6, s=90)
        else:
            axis.scatter([z], [r], color="k", marker=10, s=90)
            axis.scatter([z], [-r], color="k", marker=11, s=90)

        if text != "":
            axis.text(z, -r, text, ha="center", va="top")

    def power(self):
        """Return the optical power [diopters]."""
        phi1 = (self.n_lens - self.n_before) / self.R1
        phi2 = (self.n_after - self.n_lens) / self.R2
        return 1000 * (phi1 + phi2)

    def EFL(self):
        """Return the effective focal length [mm]."""
        return 1000 / self.power()

    def BFL(self):
        """Return the back focal length [mm]."""
        return self.n_after * self.EFL()

    def FFL(self):
        """Return the front focal length [mm]."""
        return -self.n_before * self.EFL()

    def cardinal_points(self):
        """
        Return a list of cardinal points for the lens (all in [mm]).

        Returns:
            [Front focal point, front vertex of lens, first principal plane,
            second principal plane, back vertex of lens, back focal point]

        """
        pts = np.array([self.FFL(), 0, 0, 0, 0, self.BFL()])
        return pts + self.vertex

    def image_distance(self, z_object):
        """
        Return the image location relative to the lens vertex [mm].

        Args:
            z_object:  object distance from vertex  [mm]

        """
        return self.n_after / (1 / self.EFL() + self.n_before / z_object)

    def object_distance(self, z_image):
        """
        Return the object distance from lens vertex for an image [mm].

        Args:
            z_image:   image distance from vertex   [mm]

        """
        return self.n_before / (self.n_after / z_image - 1 / self.EFL())

    def shape(self):
        """Return the Coddington shape factor [-]."""
        return (1 / self.R2 + 1 / self.R1) / (1 / self.R1 - 1 / self.R2)

    def position(self, z_object):
        """
        Return the Coddington position factor [-].

        Args:
            z_object:  object distance from vertex  [mm]
        """
        z_image = self.image_distance(z_object)
        return (1 / z_image + 1 / z_object) / (1 / z_object - 1 / z_image)

    def transverse_magnification(self, z_object):
        """
        Return the transverse magnification [-].

        Args:
            z_object:  object distance from vertex  [mm]

        """
        return (self.image_distance(z_object) / self.n_after) / (z_object / self.n_before)

    def longitudinal_magnification(self, z_object):
        """
        Return the longitudinal (axial) magnification [-].

        Args:
            z_object:  object distance from vertex  [mm]

        """
        return self.n_after / self.n_before * self.transverse_magnification(z_object) ** 2

    def u_k_prime(self, z_object, h_lens):
        """
        Return the final slope of the axial ray [radians].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        z_image = self.image_distance(z_object)
        return -h_lens / z_image

    def TSC(self, z_object, h_lens, seidel=False):
        """
        Return the tansverse spherical aberration [mm].

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            seidel:    whether to return Seidel coefficients
        """
        z_image = self.image_distance(z_object)
        c1 = 1 / self.R1
        v = 1 / z_object
        c = 1 / self.R1 - 1 / self.R2
        G1 = self.n_lens**2 * (self.n_lens - 1) / 2
        G2 = (2 * self.n_lens + 1) * (self.n_lens - 1) / 2
        G3 = (3 * self.n_lens + 1) * (self.n_lens - 1) / 2
        G4 = (self.n_lens + 2) * (self.n_lens - 1) / 2 / self.n_lens
        G5 = 2 * (self.n_lens**2 - 1) / self.n_lens
        G6 = (3 * self.n_lens + 2) * (self.n_lens - 1) / 2 / self.n_lens
        s1 = G1 * c * c * c - G2 * c * c * c1 + G3 * c * c * v
        s1 += G4 * c * c1 * c1 - G5 * c * c1 * v + G6 * c * v * v
        tsc = -(h_lens**3) * z_image * s1
        if seidel:
            s = -2 * (1.0) * self.u_k_prime(z_object, h_lens)
            return s * tsc
        return tsc

    def CC(self, z_object, h_lens, H, seidel=False):
        """
        Return the sagittal coma [mm].

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        v = 1 / z_object
        c1 = 1 / self.R1
        c = 1 / self.R1 - 1 / self.R2
        G5 = (self.n_lens**2 - 1) / (2 * self.n_lens)
        G7 = (2 * self.n_lens + 1) * (self.n_lens - 1) / (2 * self.n_lens)
        G8 = self.n_lens * (self.n_lens - 1) / 2
        total = G5 * c * c1 - G7 * c * v - G8 * c * c
        cc = -H * h_lens**2 * total
        if seidel:
            s = -2 * (1.0) * self.u_k_prime(z_object, h_lens)
            return s * cc
        return cc

    def TAC(self, z_object, h_lens, H, seidel=False):
        """
        Return the transverse astigmatism [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        tac = H**2 / self.EFL() * self.u_k_prime(z_object, h_lens) / 2
        if seidel:
            tac *= -2 * (1.0) * self.u_k_prime(z_object, h_lens)
        return tac

    def TPC(self, z_object, h_lens, H, seidel=False):
        """
        Return the Petzval curvature [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        tpc = self.TAC(z_object, h_lens, H) / self.n_lens
        if seidel:
            tpc *= -2 * (1.0) * self.u_k_prime(z_object, h_lens)
        return tpc

    def DC(self, _z_object, _h_lens, _H, seidel=False):
        """
        Return the distortion [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
            seidel:    whether to return Seidel coefficients
        """
        _ = seidel  # keep API consistent with other aberration methods
        return 0

    def SC(self, z_object, h_lens):
        """
        Return the longitudinal spherical aberration [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        tsc = self.TSC(z_object, h_lens)
        sc = tsc / (-self.u_k_prime(z_object, h_lens))
        return sc

    def CC3(self, z_object, h_lens, H):
        """
        Return the tangential coma [mm].

        Equations from Applied Optics and Optical Design by Conrady
        (eqn TL 10** on page 96 matches OSLO perfectly).

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        return 3 * self.CC(z_object, h_lens, H)

    def AC(self, z_object, h_lens, H):
        """
        Return the longitudinal astigmatism [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        tac = self.TAC(z_object, h_lens, H)
        tc = tac / (-self.u_k_prime(z_object, h_lens))
        return tc

    def PC(self, z_object, h_lens, H):
        """
        Return the longitudinal Petzval [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        tpc = self.TPC(z_object, h_lens, H)
        tc = tpc / (-self.u_k_prime(z_object, h_lens))
        return tc

    def tangential_curvature(self, z_object, h_lens, H):
        """
        Return the tangential curvature [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         distance to axis in image plane       [mm]
        """
        ac = self.AC(z_object, h_lens, H)
        pc = self.PC(z_object, h_lens, H)
        z_t = pc + 3 * ac
        return z_t

    def TAchC(self, z_object, h_lens):
        """
        Return the first-order transverse axial color [mm].

        Args:
            z_object:  location of object                    [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        tachc = h_lens**2 / self.EFL() / (self.abbe * self.u_k_prime(z_object, h_lens))
        return tachc

    def LchC(self, z_object, h_lens):
        """
        Return the first-order longitudinal axial color [mm].

        Args:
            z_object:  location of object                    [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return self.TSchC(z_object, h_lens) // (-self.u_k_prime(z_object, h_lens))

    def TchC(self, _z_object, _h_lens):
        """
        Return the first-order lateral color [mm].

        Args:
            z_object:  location of object                    [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return 0

    def TSchC(self, z_object, h_lens):
        """
        Return the transverse secondary spectrum contribution [mm].

        NEEDS WORK TO ESTIMATE

        Args:
            z_object:  location of object                    [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        P = 1400 * self.abbe
        return P * self.TAchC(z_object, h_lens)

    def SchC(self, z_object, h_lens):
        """
        Return the longitudinal secondary spectrum contribution [mm].

        Args:
            z_object:  location of object                    [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        return self.TSchC(z_object, h_lens) // (-self.u_k_prime(z_object, h_lens))

    def natural_stop(self, z_object):
        """
        Return the natural stop position relative to lens vertex [mm].

        A limiting aperture located at the natural stop location should
        minimize or eliminate coma.

        Equations from Hopkins 1950 page 103.

        Args:
            z_object:  object distance from vertex           [mm]
        """
        h_lens = 1  # doesn't affect stop position
        H = 1  # same, these are just placeholders
        tsc = self.TSC(z_object, h_lens)
        coma = self.CC(z_object, h_lens, H)
        Qp = coma / tsc * h_lens / H

        # axial position assuming the stop is an entrance pupil
        z_stop = Qp / (1 / self.EFL() + (1 + Qp) / z_object)

        # if axial position is positive, recalculate becase stop is an exit pupil
        if z_stop > 0:
            z_stop = self.image_distance(z_stop)

        return z_stop

    def spherical_blur_location(self, z_object, h_lens):
        """
        Return the minimum spherical blur location relative to vertex [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        efl = self.EFL()
        z_image = self.image_distance(z_object)
        D = 2 * h_lens
        f_number = efl / D
        tsc = self.TSC(z_object, h_lens)
        defocus = 1.5 * tsc * f_number
        return defocus + z_image

    def astigmatic_blur_location(self, z_object, h_lens, H):
        """
        Return the minimum astigmatism location relative to vertex [mm].

        This location is halfway between the sagittal focus and
        the tangential focus.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
        """
        z_image = self.image_distance(z_object)
        tac = self.TAC(z_object, h_lens, H)
        ac = self.AC(z_object, h_lens, H)
        defocus = 0.5 * (tac + ac)
        return defocus + z_image

    def _spherical_blur(self, z_object, h_lens):
        """
        Return the minimum spherical blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
        """
        tsc = self.TSC(z_object, h_lens)
        blur = abs(tsc / 2)
        return blur

    def _chromatic_blur(self, h_lens):
        """
        Return the minimum chromatic blur diameter [mm].

        Args:
            h_lens:    height of ray at lens                 [mm]
        """
        efl = self.EFL()
        D = 2 * h_lens
        f_number = efl / D
        blur = efl / (2 * self.abbe * f_number)
        return abs(blur)

    def _comatic_blur(self, z_object, h_lens, H):
        """
        Return the minimum comatic blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
        """
        return abs(self.CC(z_object, h_lens, H))

    def _astigmatic_blur(self, z_object, h_lens, H):
        """
        Return the minimum astigmatic blur diameter [mm].

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
        """
        return abs(2 * self.TAC(z_object, h_lens, H))

    def blurs(self, z_object, h_lens, H):
        """
        Return a list of blur diameters (all in [mm]).

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]

        Returns:
            [Spherical, Chromatic, Comatic, Astigmatic]
        """
        spy_blur = self._spherical_blur(z_object, h_lens)
        chr_blur = self._chromatic_blur(h_lens)
        com_blur = self._comatic_blur(z_object, h_lens, H)
        ast_blur = self._astigmatic_blur(z_object, h_lens, H)
        return np.array([spy_blur, chr_blur, com_blur, ast_blur])

    def aberrations(self, z_object, h_lens, H, seidel=False):
        """
        Return the transverse third-order aberrations.

        By default, Smith aberrations are returned, if Seidel
        aberrations [S1,S2,S3,S4,S5] are desired, pass seidel=True.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
            seidel:    whether to return Seidel coefficients

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [mm]
        """
        tsc = self.TSC(z_object, h_lens, seidel=seidel)
        cc = self.CC(z_object, h_lens, H, seidel=seidel)
        tac = self.TAC(z_object, h_lens, H, seidel=seidel)
        tpc = self.TPC(z_object, h_lens, H, seidel=seidel)
        dc = self.DC(z_object, h_lens, H, seidel=seidel)
        return np.array([tsc, cc, tac, tpc, dc])

    def aberrations_with_stop(self, z_object, h_lens, H, z_stop, seidel=False):
        """
        Return the aberrations based on stop position (all in mm).

        The stop-shift equations are used to determine the appropriate
        aberrations.  This means that the diameter of the stop DOES NOT
        affect the aberrations.  Instead, the stop is implicitly resized
        so that the marginal ray at the lens just touches the edge of the
        stop.

        Args:
            z_object:  object distance from vertex           [mm]
            h_lens:    height of ray at lens                 [mm]
            H:         height of ray in image plane          [mm]
            z_stop:    location of stop relative to vertex   [mm]
            seidel:    whether to return Seidel coefficients

        Returns:
            [TSC,CC,TAC,TPC,DC]                              [mm]
        """
        S1, S2, S3, S4, S5 = self.aberrations(z_object, h_lens, H, seidel=seidel)

        z_image = self.image_distance(z_object)

        if z_stop > 0:
            y_bar = -z_stop / (z_image - z_stop) * H
        else:
            y_bar = -z_stop / z_image * H

        Q = y_bar / h_lens

        S1_star = S1
        S2_star = S2 + Q * S1
        S3_star = S3 + 2 * Q * S2 + Q**2 * S1
        S4_star = S4
        S5_star = S5 + Q * S4 + 3 * Q * S3 + 3 * Q**2 * S2 + Q**3 * S1

        return np.array([S1_star, S2_star, S3_star, S4_star, S5_star])

    def nominal_thickness(self, edge=1):
        """
        Return a plausible thickness for a lens [mm].

        The surface curvature and the lens diameter do not determine the
        thickness of the lens.  However, physical constraints on the lens
        require the negative lenses to have at least a millimeter of thickness
        and usually one-tenth of the lens diameter.  Positive lenses should
        have edges that are at least a millimeter thick to prevent chipping.

        Solutions are based on equations in Kingslake, Lens Design Fundamentals,
        section 2.4.3 which has formulas for diameter from thickness.

        Args:
            edge:      minimal thickness or edge thickness           [mm]
        """
        if self.EFL() < 0:
            return max(self.D / 10, edge)

        Y = min([self.D / 2, abs(0.9 * self.R1), abs(0.9 * self.R2)])
        temp1 = 2 * np.sqrt((self.R1**2 - Y**2) * (self.R2**2 - Y**2))

        if self.R2 < 0 < self.R1:
            temp2 = -np.sqrt(self.R1**2 + self.R2**2 - 2 * Y**2 + temp1)
        else:
            temp2 = np.sqrt(self.R1**2 + self.R2**2 - 2 * Y**2 - temp1)

        return self.R1 - self.R2 + temp2 + edge

    def polygon(self, N=15):
        """
        Return a (2N,2) list of points for drawing a lens (all in mm).

        Args:
            N: number of points for front and back surfaces

        """
        pts = np.zeros((2 * N, 2))

        t = self.nominal_thickness()

        # front face
        max_theta = abs(np.arcsin(self.D / 2 / self.R1))
        theta1 = np.linspace(-max_theta, max_theta, N)

        if self.R1 > 0:
            pts[0:N, 0] = self.vertex + abs(self.R1) * (1 - np.cos(theta1))
        else:
            pts[0:N, 0] = self.vertex - abs(self.R1) * (1 - np.cos(theta1))

        pts[0:N, 1] = abs(self.R1) * np.sin(theta1)

        # back face
        max_theta = abs(np.arcsin(self.D / 2 / self.R2))
        theta2 = np.linspace(max_theta, -max_theta, N)

        if self.R2 > 0:
            pts[N : 2 * N, 0] = self.vertex + t + abs(self.R2) * (1 - np.cos(theta2))
        else:
            pts[N : 2 * N, 0] = self.vertex + t - abs(self.R2) * (1 - np.cos(theta2))

        pts[N : 2 * N, 1] = abs(self.R2) * np.sin(theta2)

        return pts

    def front_surface(self):
        """Return Spherical object for front surface."""
        s = surface.Spherical(self.n_before, self.n_lens, self.R1, vertex=self.vertex)
        return s

    def back_surface(self):
        """Return Spherical object for back surface."""
        s = surface.Spherical(self.n_lens, self.n_after, self.R2, vertex=self.vertex)
        return s

    def raytrace(self, z_start, y_start, u_start, z_final):
        """
        Trace paraxial rays from a starting point through lens to a final plane.

        Propagate rays through a lens using the paraxial approximation but
        and assuming that any bending takes place in a plane containing the
        lens vertex.

        If more than one ray is traced, then the returned heights are a 2D
        array with each row corresponding to a different ray.

        Args:
            z_start:   starting position on optical axis   [mm]
            y_start:   starting height above optical axis  [mm]
            u_start:   starting angle                      [mm]
            z_final:   ending position on the optical axis [mm]

        Returns:
            z, y

        """
        z_lens = self.vertex
        y_lens = y_start + u_start * (z_lens - z_start)

        if not np.isscalar(y_lens) and np.isscalar(y_start):
            y_start = np.full_like(y_lens, y_start)

        s1 = self.front_surface()
        u_lens = s1.refract(y_lens, u_start)

        s2 = self.back_surface()
        y_final, _ = s2.refract_and_move(y_lens, u_lens, (z_final - z_lens))

        z = np.array([z_start, z_lens, z_final])
        y = np.array([y_start, y_lens, y_final]).T.tolist()

        return z, y

    #     def draw_axial_ray(self, z_object, y_object, stop=None, virtual=True, **kwargs):
    #         """
    #         Draw a paraxial axial ray from base of object through lens.
    #
    #         When a stop is present, the ray will be a marginal ray set by the stop.
    #
    #         *Not tested for objects on the right side of the lens.*
    #
    #         Args:
    #             z_object:  object distance from vertex           [mm]
    #             y_object:  object height above optical axis      [mm]
    #             stop:      aperture stop data object
    #             virtual:   include lines to virtual image
    #
    #         """
    #         z_image = self.image_distance(z_object)
    #
    #         y_lens = self.D/2
    #
    #         if stop:
    #             y_stop = stop.D/2
    #             z_stop = stop.vertex - self.vertex
    #             if z_object < z_stop < self.vertex:
    #                 y_lens = y_stop * z_object/(z_object-z_stop)
    #             if self.vertex < z_stop < z_image:
    #                 y_lens = y_stop * z_image/(z_image-z_stop)
    #
    #         if z_image > 0:
    #             z = np.array([z_object, 0, z_image]) + self.vertex
    #             plt.plot(z, [0, y_lens, 0], **kwargs)
    #             return
    #
    #         z = np.array([z_object, 0, -z_image]) + self.vertex
    #         plt.plot(z, [0, y_lens, 2*y_lens], **kwargs)
    #         if virtual:
    #             plt.plot([self.vertex, z_image+self.vertex], [y_lens, 0],
    #                      **kwargs, linestyle=':')
    #
    #     def draw_principal_ray(self, z_object, y_object, stop=None, virtual=True, **kwargs):
    #         """
    #         Draw a paraxial principal ray from top of object through lens.
    #
    #         Args:
    #             z_object:  object distance from vertex           [mm]
    #             y_object:  object height above optical axis      [mm]
    #             stop:      aperture stop data object
    #             virtual:   include lines to virtual image
    #
    #         """
    #         z_image = self.image_distance(z_object)
    #         y_image = y_object * z_image/z_object
    #
    #         y_lens = 0
    #
    #         if stop:
    #             z_stop = stop.vertex - self.vertex
    #             if z_object < z_stop < 0:
    #                 y_lens = -y_object * z_stop/(z_object-z_stop)
    #             if 0 < z_stop < z_image:
    #                 y_lens = -y_image * z_stop/(z_image-z_stop)
    #
    #         if z_image > 0:
    #             z = np.array([z_object, 0, z_image]) + self.vertex
    #             plt.plot(z, [y_object, y_lens, y_image], **kwargs)
    #             return
    #
    #         z = np.array([z_object, 0, -z_image]) + self.vertex
    #         plt.plot(z, [y_object, y_lens, -y_image+2*y_lens], **kwargs)
    #         if virtual:
    #             plt.plot([self.vertex, z_image+self.vertex], [y_lens, y_image],
    #                      **kwargs, linestyle=':')
    #
    #     def draw_horizontal_ray(self, z_object, y_object, stop=None, virtual=True, **kwargs):
    #         """
    #         Draw a paraxial horizontal ray from top of object through lens.
    #
    #         Args:
    #             z_object:  object distance from vertex           [mm]
    #             y_object:  object height above optical axis      [mm]
    #             stop:      aperture stop data object
    #             virtual:   include lines to virtual image
    #
    #         """
    #         z_image = self.image_distance(z_object)
    #         y_image = y_object * z_image/z_object
    #
    #         if z_image > 0:
    #             z = np.array([z_object, 0, z_image]) + self.vertex
    #             plt.plot(z, [y_object, y_object, y_image], **kwargs)
    #             return
    #
    #         z = np.array([z_object, 0, -z_image]) + self.vertex
    #         plt.plot(z, [y_object, y_object, 2*y_object-y_image], **kwargs)
    #         if not virtual:
    #             return
    #
    #         if self.EFL() > 0:
    #             plt.plot([self.vertex, z_image+self.vertex], [y_object, y_image],
    #                      **kwargs, linestyle=':')
    #         else:
    #             plt.plot([self.vertex, self.EFL()+self.vertex], [y_object, 0],
    #                      **kwargs, linestyle=':')
    #
    #     def draw_system(self, z_object, y_object, stop=None, virtual=True, rays=True, arrows=True):
    #         """
    #         Draw non-aberrated rays from an object through a thin lens.
    #
    #         Args:
    #             z_object:  object distance from vertex           [mm]
    #             y_object:  object height above optical axis      [mm]
    #             stop:      aperture stop data object
    #             virtual:   include lines to virtual image
    #             rays:      include rays in drawing
    #
    #         """
    #         _, ax = plt.subplots()
    #
    #         if arrows:
    #             self.draw(ax)
    #         else:
    #             pts = self.polygon()
    #             p = matplotlib.patches.Polygon(pts, True, facecolor='blue', alpha=0.1)
    #             ax.add_patch(p)
    #
    #         obj = raylens.surface.Object(z_object+self.vertex, y_object)
    #         obj.draw()
    #
    #         if stop:
    #             stop.draw()
    #
    #         if rays:
    #             z_image = self.image_distance(z_object)
    #             y_image = y_object * z_image/z_object
    #             img = raylens.surface.Object(z_image+self.vertex, y_image)
    #             img.draw()
    #
    #             self.draw_axial_ray(z_object, y_object, stop,
    #                                 virtual=virtual, color='red')
    #             self.draw_horizontal_ray(
    #                 z_object, y_object, stop, virtual=virtual, color='blue')
    #             self.draw_principal_ray(
    #                 z_object, y_object, stop, virtual=virtual, color='blue')
    #
    #         plt.plot([self.EFL()+self.vertex], [0],
    #                  'o', color='black', markersize=6)
    #
    #         plt.axhline(0, color='black', linestyle='-.')
    #         plt.xlabel("Position along Optical Axis [mm]")
    #         plt.ylabel("Height above Optical Axis [mm]")
    #         plt.title("z$_{object}$=%.0fmm, f=%.0fmm" % (z_object, self.EFL()))

    def draw_system(self, z_start, y_start, z_final=None, rays=True, stop=None, virtual=True):
        """Draw non-aberrated rays from an object through a thin lens.

        Args:
            z_start (float): Object distance from lens vertex when ``z_final``
                is omitted; otherwise absolute starting axial position.
            y_start (float): Object height when ``z_final`` is omitted;
                otherwise starting ray height.
            z_final (float): Final axial position for drawing/tracing. If
                omitted, draw object/image using lens-centered convention.
            rays (bool): If True, draw the principal rays.
            stop: Optional aperture stop object with ``vertex``, ``D``, and
                ``draw()`` attributes.
            virtual (bool): Include virtual-image construction rays when
                ``z_final`` is omitted.
        """
        lay = layout.Thin(self, stop=stop)
        if z_final is None:
            lay.draw_object_image(z_start, y_start, rays=rays, virtual=virtual)
        else:
            lay.draw_system(z_start, y_start, z_final, rays=rays)

    def draw_object_image(self, z_object, y_object, _rays=True, _virtual=True, stop=None):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
            z_object (float): Object distance from the lens vertex.
            y_object (float): Object height above the optical axis.
            rays (bool): If True, draw principal rays.
            virtual (bool): If True, include virtual-image rays.
            stop: Optional aperture stop object with ``vertex``, ``D``, and
                ``draw()`` attributes.
        """
        lay = layout.Thin(self, stop=stop)
        lay.draw_object_image(z_object, y_object, rays=_rays, virtual=_virtual)


class Simple(Lens):
    """Create a new thin lens with focal length."""

    def __init__(self, f, vertex=0, D=None, auto_half_angle_deg=15.0):
        """
        Create a thin lens with focal length f.

        Args:
            f:         focal length of lens                  [mm]
            vertex:    location of lens on optical axis      [mm]
            D:         optional lens diameter [mm]
            auto_half_angle_deg: automatic half-angle for aperture
                                 when ``D`` is omitted.

        """
        super().__init__(1.5, f, -f, vertex=vertex, D=D, auto_half_angle_deg=auto_half_angle_deg)


class Shaped(Lens):
    """Create a new thin lens with specific Coddington shape factor."""

    def __init__(self, n_lens, f, shape, vertex=0, D=None, auto_half_angle_deg=15.0):
        """Create a thin lens with specific focal length and shape.

        Args:
            n_lens (float): Refractive index of the lens material.
            f (float): Desired focal length.
            shape (float): Coddington shape factor.
            vertex (float): Lens vertex location on the optical axis.
            D (float | None): Optional lens diameter.
            auto_half_angle_deg (float): Automatic half-angle for aperture
                when ``D`` is omitted.
        """
        alpha = 2 * f * (n_lens - 1)
        R1 = alpha / (shape + 1) if shape != -1 else np.inf
        R2 = alpha / (shape - 1) if shape != 1 else np.inf
        super().__init__(n_lens, R1, R2, vertex=vertex, D=D, auto_half_angle_deg=auto_half_angle_deg)


class ComaFree(Lens):
    """Create a coma-free thin lens."""

    def __init__(self, n_lens, f, z_object, vertex=0, D=None, auto_half_angle_deg=15.0):
        """
        Create a coma-free thin lens with for a specific object distance.

        Args:
            n_lens:    index of refraction of lens           [-]
            f:         focal length of lens                  [mm]
            z_object:  object distance from lens vertex      [mm]
            vertex:    location of lens on optical axis      [mm]
            D:         optional lens diameter [mm]
            auto_half_angle_deg: automatic half-angle for aperture
                                 when ``D`` is omitted.

        """
        lens = Simple(f, D=D, auto_half_angle_deg=auto_half_angle_deg)
        p = lens.position(z_object)
        G = (2 * n_lens + 1) / (4 * n_lens)
        W = (n_lens + 1) / (4 * n_lens * (n_lens - 1))
        shape = -G / W * p
        alpha = 2 * f * (n_lens - 1)
        R1 = alpha / (shape + 1) if shape != -1 else np.inf
        R2 = alpha / (shape - 1) if shape != 1 else np.inf
        super().__init__(n_lens, R1, R2, vertex=vertex, D=D, auto_half_angle_deg=auto_half_angle_deg)


class MinSpherical(Lens):
    """Create a thin lens with minimal spherical aberration."""

    def __init__(self, n_lens, f, z_object, vertex=0, D=None, auto_half_angle_deg=15.0):
        """
        Create a thin lens with minimal spherical aberration.

        Args:
            n_lens:    index of refraction of lens           [-]
            f:         focal length of lens                  [mm]
            z_object:  object distance from lens vertex      [mm]
            vertex:    location of lens on optical axis      [mm]
            D:         optional lens diameter [mm]
            auto_half_angle_deg: automatic half-angle for aperture
                                 when ``D`` is omitted.

        """
        lens = Simple(f, D=D, auto_half_angle_deg=auto_half_angle_deg)
        p = lens.position(z_object)
        shape = -2 * (n_lens**2 - 1) * p / (n_lens + 2)
        alpha = 2 * f * (n_lens - 1)
        R1 = alpha / (shape + 1) if shape != -1 else np.inf
        R2 = alpha / (shape - 1) if shape != 1 else np.inf
        super().__init__(n_lens, R1, R2, vertex=vertex, D=D, auto_half_angle_deg=auto_half_angle_deg)


class Aplanatic(Lens):
    """
    Create an aplanatic thin lens.

    An aplanatic thin lens has no spherical or comatic aberrations
    (Mahajan, Optical Imaging and Aberrations, Vol 1, section 5.10.5).

    Note that the index of refraction is no longer a free parameter, but is
    determined by the choice of f and z_object.
    """

    def __init__(self, f, z_object, vertex=0, D=None, auto_half_angle_deg=15.0):
        """
        Create an aplanatic thin lens.

        Args:
            f:         focal length of lens                  [mm]
            z_object:  object distance from lens vertex      [mm]
            vertex:    location of lens on optical axis      [mm]
            D:         optional lens diameter [mm]
            auto_half_angle_deg: automatic half-angle for aperture
                                 when ``D`` is omitted.

        """
        if not np.isfinite(z_object):
            raise ValueError("Aplanatic lens requires a finite object distance")

        lens = Simple(f, D=D, auto_half_angle_deg=auto_half_angle_deg)
        z_image = lens.image_distance(z_object)

        if lens.position(z_object) > 0:
            n_lens = f / (z_object + f)
            R1 = z_object
            R2 = z_image / (n_lens + 1)
        else:
            n_lens = 1 + z_object / f
            R1 = z_object / (n_lens + 1)
            R2 = z_image

        super().__init__(n_lens, R1, R2, vertex=vertex, D=D, auto_half_angle_deg=auto_half_angle_deg)


class ThinLens(Simple):
    """Geometric thin-lens adapter with a legacy two-surface call pattern."""

    def __init__(self, xyz=(0, 0, 0), focal_length=10.0, diameter=10.0, thickness=1e-3):
        """Initialize a thin lens from point ``xyz`` and focal length.

        Args:
            xyz: Lens center point (only ``xyz[1]`` and ``xyz[2]`` are used).
            focal_length: Effective focal length.
            diameter: Lens diameter used for stop clipping and drawing.
            thickness: Synthetic spacing between surface 1 and 2 for
                two-surface stepping compatibility.
        """
        self.xyz = np.array(xyz, dtype=float)
        self.thickness = float(thickness)
        super().__init__(f=float(focal_length), vertex=float(self.xyz[2]), D=float(diameter))

    def distance(self, ray, which_surface=1):
        """Return distance to selected lens plane.

        Args:
            ray: Ray with ``xyz`` and ``uvw`` attributes.
            which_surface: ``1`` for front plane, otherwise back plane.
        """
        if not hasattr(ray, "xyz") or not hasattr(ray, "uvw"):
            raise TypeError("ray must provide xyz and uvw attributes")

        z_target = self.vertex if which_surface == 1 else self.vertex + self.thickness
        direction = np.asarray(ray.uvw, dtype=float)
        w = direction[2]
        if abs(w) < 1e-12:
            return np.inf
        origin = np.asarray(ray.xyz, dtype=float)
        return (z_target - origin[2]) / w

    def refract(self, ray, which_surface=1):
        """Return refracted direction using split paraxial lens power.

        Args:
            ray: Ray with ``xyz`` and ``uvw`` attributes.
            which_surface: Surface selector used for split-power stepping.
        """
        if not hasattr(ray, "xyz") or not hasattr(ray, "uvw"):
            raise TypeError("ray must provide xyz and uvw attributes")

        point = np.asarray(ray.xyz, dtype=float)
        direction = np.asarray(ray.uvw, dtype=float)
        y_rel = point[1] - self.xyz[1]
        slope = direction[1] / direction[2]
        delta_slope = y_rel / self.EFL()
        slope_out = slope - 0.5 * delta_slope if which_surface in (1, 2) else slope - delta_slope

        z_sign = 1.0 if direction[2] >= 0 else -1.0
        wz = z_sign / np.sqrt(1 + slope_out**2)
        wy = slope_out * wz
        return np.array([0.0, wy, wz])

    def draw_zy(self):
        """Draw lens in the ``z-y`` view using the optional ``xyz[1]`` offset."""
        z = self.vertex
        yc = self.xyz[1]
        h = self.D / 2
        plt.plot([z, z], [yc - h, yc + h], ":r")
