"""
Paraxial models for finite-thickness spherical lenses.

This module defines `Lens`, a thick-lens model with two spherical interfaces
and nonzero center thickness, plus convenience constructors for common design
targets (`ComaFree`, `MinSpherical`, `Aplanatic`, and `Thorlabs` presets).

The core class supports:

- first-order properties (power, EFL, BFL, FFL, principal-plane separation)
- object/image conjugates and magnifications
- surface extraction for sequential ray tracing
- simple layout plotting through `raylens.layout`

Conventions:
    - `z` is along the optical axis; `vertex` is the first-surface position.
    - `R1` and `R2` are front/back surface radii.
    - `t` is center thickness from front to back vertex.
    - Lengths are in mm, and powers are in diopters.

Examples:
    Build a thick lens and inspect cardinal properties::

        from raylens import thick

        lens = thick.Lens(
            n_lens=1.517,
            R1=100.0,
            R2=-100.0,
            t=8.0,
            n_before=1.0,
            n_after=1.0,
            vertex=0.0,
            D=25.0,
        )
        print(lens.EFL(), lens.BFL(), lens.FFL(), lens.hiatus())

    Compute conjugates and magnification for an object distance::

        z_object = -300.0
        z_image = lens.image_distance(z_object)
        m_t = lens.transverse_magnification(z_object)
        print(z_image, m_t)

    Compute third-order aberrations, and move the stop behind the lens::

        h_lens, H = 10.0, 5.0
        print(lens.aberrations(z_object, h_lens, H))
        print(lens.aberrations_with_stop(z_object, h_lens, H, z_stop=20.0))
        print(lens.LchC(z_object, h_lens), lens.blurs(z_object, h_lens, H))

    Draw principal rays and object/image geometry::

        import matplotlib.pyplot as plt

        lens.draw_system(z_start=-300.0, y_start=20.0, z_final=200.0, rays=True)
        lens.draw_object_image(z_object=-300.0, y_object=20.0)
        plt.show()
"""

import numpy as np
import matplotlib.patches
import matplotlib.pyplot as plt

from raylens import surface, layout
from raylens._third_order import ThirdOrder
from raylens._paraxial_math import add_powers, aplanatic_index, conjugate, divide, magnification, two_powers

__all__ = ["Lens", "back_radius", "ComaFree", "MinSpherical", "Aplanatic", "Amici", "Bravais", "Thorlabs"]


class Lens(ThirdOrder):
    """
    A class to do calculations for a paraxial thick lens.

    Third-order aberrations use the height of the axial ray at the front
    vertex, and have the stop at the front vertex unless its position is given.
    """

    def __init__(self, n_lens, R1, R2, t, n_before=1, n_after=1, vertex=0, D=25, abbe=65):
        """Initialize thick lens object.

        Args:
            n_lens (float): Refractive index of the lens material.
            R1 (float): Radius of curvature of the front surface.
            R2 (float): Radius of curvature of the back surface.
            t (float): Center thickness of the lens.
            n_before (float): Refractive index before the lens.
            n_after (float): Refractive index after the lens.
            vertex (float): Vertex location of the front surface.
            D (float): Clear aperture diameter.
            abbe (float): Abbe number used for chromatic-aberration estimates.
        """
        self.vertex = vertex
        self.R1 = R1
        self.R2 = R2
        self.t = t
        self.n_lens = n_lens
        self.n_before = n_before
        self.n_after = n_after
        self.D = D
        self.abbe = abbe

    def power(self):
        """Effective power of a thick lens [diopters]."""
        return 1000 * self._power()

    def _power(self):
        """Effective power of a thick lens [1/mm]."""
        phi1 = (self.n_lens - self.n_before) / self.R1
        phi2 = (self.n_after - self.n_lens) / self.R2
        return add_powers(phi1, phi2, -self.t * phi1 * phi2 / self.n_lens)

    def _matrix(self):
        """Return the elements of the matrix from the front to the back vertex."""
        phi1 = (self.n_lens - self.n_before) / self.R1
        phi2 = (self.n_after - self.n_lens) / self.R2
        t = self.t / self.n_lens
        return 1 - t * phi1, t, -self._power(), 1 - t * phi2

    def EFL(self):
        """Effective focal length of a thick lens [mm]."""
        return divide(1, self._power())

    def BFL(self):
        """Back focal length of a thick lens [mm]."""
        a, _, c, _ = self._matrix()
        return divide(self.n_after * a, -c)

    def FFL(self):
        """Front focal length of a thick lens [mm]."""
        _, _, c, d = self._matrix()
        return -divide(self.n_before * d, -c)

    def hiatus(self):
        """Distance or hiatus between principal planes [mm]."""
        _, _, pp1, pp2, _, _ = self.cardinal_points()
        return pp2 - pp1

    def cardinal_points(self):
        """
        Positions of the cardinal points of a thick lens on the optical axis.

        Returns:
            [Front focal point, front face of lens, first principal plane,
            second principal plane, back face of lens, back focal point]
        """
        a, _, c, d = self._matrix()
        pp1 = divide(self.n_before * (1 - d), -c)
        pp2 = self.t - divide(self.n_after * (1 - a), -c)
        pts = np.array([self.FFL(), 0, pp1, pp2, self.t, self.t + self.BFL()])
        return pts + self.vertex

    def image_distance(self, z_object):
        """Image location of an object passing through a thick lens.

        Args:
            z_object (float): Object position relative to the front vertex.

        Returns:
            image position relative to the front vertex
        """
        return self.t + self.n_after * conjugate(*self._matrix(), -z_object / self.n_before)

    def object_distance(self, z_image):
        """
        Object location of an image created with a thick lens.

        Args:
            z_image: location of image relative to front vertex [mm]

        Returns:
            object position relative to front vertex [mm]
        """
        a, b, c, d = self._matrix()
        return -self.n_before * conjugate(d, b, c, a, (z_image - self.t) / self.n_after)

    def transverse_magnification(self, z_object):
        """
        Transverse magnification of a thick lens.

        Args:
            z_object: location of object relative to front vertex [mm]

        Returns:
            height of the image divided by the height of the object
        """
        _, _, c, d = self._matrix()
        return magnification(c, d, -z_object / self.n_before)

    def axial_magnification(self, z_object):
        """Axial magnification of an object passing through a thick lens.

        Args:
            z_object (float): Object position relative to the front vertex.

        Returns:
            distance the image moves divided by the distance the object moves
        """
        return self.n_after / self.n_before * self.transverse_magnification(z_object) ** 2

    def front_surface(self):
        """Create surface object for the front surface."""
        s = surface.Spherical(self.n_before, self.n_lens, self.R1, self.vertex)
        return s

    def back_surface(self):
        """Create surface object for the back surface."""
        s = surface.Spherical(self.n_lens, self.n_after, self.R2, self.vertex + self.t)
        return s

    def polygon(self):
        """
        Create a lens polygon in the zy-plane.

        Returns:
            a polygon to attach to an axis
        """
        N = 15
        pts = np.zeros((2 * N + 1, 2))

        # front face, from bottom to top
        z, y = surface.arc_points(self.R1, self.D / 2, N)
        pts[:N, 0] = self.vertex + z
        pts[:N, 1] = y

        # back face, from top to bottom
        z, y = surface.arc_points(self.R2, self.D / 2, N)
        pts[N:-1, 0] = self.vertex + self.t + z[::-1]
        pts[N:-1, 1] = y[::-1]

        # close polygon
        pts[-1, 0] = pts[0, 0]
        pts[-1, 1] = pts[0, 1]
        return matplotlib.patches.Polygon(pts, closed=True, facecolor="blue", alpha=0.1)

    def draw(self, axis):
        """Draw self.

        Args:
            axis (matplotlib.axes.Axes | None): Matplotlib axis to draw on. Uses current axis when None.
        """
        p = self.polygon()
        axis.add_patch(p)

    def draw_system(self, z_start, y_start, z_final, rays=True, marginal=False):
        """Draw non-aberrated rays from an object through a thin lens.

        Args:
            z_start (float): Starting axial position.
            y_start (float): Starting ray height.
            z_final (float): Final axial position for drawing/tracing.
            rays (bool): If True, draw the principal rays.
            marginal (bool): If True, draw dotted marginal rays.
        """
        lay = layout.Thin(self)
        lay.draw_system(z_start, y_start, z_final, rays=rays, marginal=marginal)

    def draw_object_image(self, z_object, y_object, _rays=True, _virtual=True, marginal=False):
        """
        Draw non-aberrated rays from an object through a thin lens.

        Args:
            z_object (float): Object distance from the front vertex.
            y_object (float): Object height above the optical axis.
            rays (bool): If True, draw principal rays.
            virtual (bool): If True, include virtual-image rays.
            marginal (bool): If True, draw dotted marginal rays.
        """
        lay = layout.Thin(self)
        lay.draw_object_image(z_object, y_object, rays=_rays, virtual=_virtual, marginal=marginal)


def back_radius(n_lens, f, R1, t):
    """Return the radius of the back face that gives a lens in air a focal length f.

    Args:
        n_lens (float): Refractive index of the lens material.
        f (float): Desired effective focal length.
        R1 (float): Radius of curvature of the front surface.
        t (float): Center thickness of the lens.
    """
    phi1 = (n_lens - 1) / R1
    phi2 = (1 / f - phi1) / (1 - t * phi1 / n_lens)
    return (1 - n_lens) / phi2 if phi2 != 0 else np.inf


class ComaFree(Lens):
    """A class for coma-free thick lenses."""

    def __init__(self, n_lens, f, t, z_object, vertex=0):
        """Initialize a thick lens having no coma for a specified conditions.

        Args:
            n_lens   - index of refraction of lens     [-]
            f        - focal length of thin lens       [mm]
            z_object - location of object              [mm]

            n_lens (float): Refractive index of the lens material.
            f (float): Desired effective focal length.
            t (float): Propagation distance or center thickness, depending on context.
            z_object (float): Object distance referenced from the first vertex.
            vertex (Any): Vertex location on the optical axis.

        Returns:
            lens shape that eliminates coma            [-]
        """
        z_image = 1 / (1 / z_object + 1 / f)
        p = (1 / z_image + 1 / z_object) / (1 / z_object - 1 / z_image)
        G = (2 * n_lens + 1) / (4 * n_lens)
        W = (n_lens + 1) / (4 * n_lens * (n_lens - 1))
        shape = -G / W * p
        alpha = 2 * f * (n_lens - 1)
        R1 = alpha / (shape + 1) if shape != -1 else np.inf

        R2 = back_radius(n_lens, f, R1, t)
        super().__init__(n_lens, R1, R2, t, vertex=vertex)


class MinSpherical(Lens):
    """Thick lens with minimum spherical aberration."""

    def __init__(self, n_lens, f, t, z_object, vertex=0):
        """Create thick lens with minimal spherical aberration.

        Equations from Riedl 2009, eqn 4.5)

        Args:
            n_lens (float): Refractive index of the lens material.
            f (float): Desired effective focal length.
            t (float): Center thickness of the lens.
            z_object (float): Object distance from the front vertex.
            vertex (float): Vertex location on the optical axis.
        """
        z_image = 1 / (1 / z_object + 1 / f)
        p = (1 / z_image + 1 / z_object) / (1 / z_object - 1 / z_image)
        shape = -2 * (n_lens**2 - 1) * p / (n_lens + 2)
        alpha = 2 * f * (n_lens - 1)
        R1 = alpha / (shape + 1) if shape != -1 else np.inf

        R2 = back_radius(n_lens, f, R1, t)
        super().__init__(n_lens, R1, R2, t, vertex=vertex)


class Aplanatic(Lens):
    """Aplanatic thick lens with no coma or spherical aberration."""

    def __init__(self, f, z_object, t, vertex=0):
        """Initialize a new aplanatic thick lens for specific conditions.

        Create an aplanatic thin lens with no spherical or comatic
        aberrations using equations from Mahajan 5.10.5.

        Note that the index of refraction is no longer a free parameter,
        but is determined by the choice of f and z_object.  A ``ValueError``
        is raised if the index would not be greater than one.

        The focal length approaches f as the thickness goes to zero.

        Args:
            f        - focal length of thin lens       [mm]
            z_object - location of object              [mm]

            f (float): Desired effective focal length.
            z_object (float): Object distance referenced from the first vertex.
            t (float): Propagation distance or center thickness, depending on context.
            vertex (Any): Vertex location on the optical axis.

        Returns:
            lens object that minimizes spherical and comatic
        """
        n_lens, is_concentric = aplanatic_index(f, z_object)

        if is_concentric:
            # front face is concentric with the object, back face is aplanatic
            R1 = z_object
            R2 = (z_object - t) * n_lens / (n_lens + 1)
        else:
            # front face is aplanatic, back face is concentric with the image
            R1 = z_object / (n_lens + 1)
            R2 = z_object / n_lens - t
        super().__init__(n_lens, R1, R2, t, vertex=vertex)


class Amici(Lens):
    """
    Amici lens, a hyperhemisphere with its flat face toward the object.

    The object is at the aplanatic point of the spherical face, so that face
    adds no spherical aberration, coma, or astigmatism.  The virtual image is
    magnified by n_lens**2 when the object touches the flat face.

    See Mahajan, Optical Imaging and Aberrations, problems 1.16 and 5.11, and
    Smith, Modern Optical Engineering, figure 17.9.
    """

    def __init__(self, n_lens, R, z_object=0, n_before=1, vertex=0):
        """
        Create an Amici lens with a spherical face of radius R.

        The object may touch the flat face, or be some distance in front of
        it.  Use n_before for the index of the immersion oil between them.  The
        flat face adds no aberrations when the oil matches the lens.

        Args:
            n_lens (float): Refractive index of the lens material.
            R (float): Radius of the spherical face, which is positive.
            z_object (float): Object distance from the flat face, zero or negative.
            n_before (float): Refractive index between the object and the lens.
            vertex (float): Position of the flat face on the optical axis.
        """
        if R <= 0:
            raise ValueError("The radius of an Amici lens must be positive")
        if z_object > 0:
            raise ValueError("The object must be in front of an Amici lens")
        # the flat face moves the object to z_object * n_lens / n_before
        t = R + R / n_lens + z_object * n_lens / n_before
        if t <= 0:
            raise ValueError("The object is too far from the flat face of the Amici lens")
        # angle at the center of the sphere from the back vertex to the edge of the flat face
        self._edge = np.arccos((R - t) / R)
        super().__init__(n_lens, np.inf, -R, t, n_before=n_before, vertex=vertex, D=2 * R * np.sin(self._edge))

    def polygon(self):
        """
        Create a lens polygon in the zy-plane.

        Returns:
            a polygon to attach to an axis
        """
        # the closing line is the flat face
        theta = np.linspace(-self._edge, self._edge, 61)
        R = -self.R2
        pts = np.transpose([self.vertex + self.t - R + R * np.cos(theta), R * np.sin(theta)])
        return matplotlib.patches.Polygon(pts, closed=True, facecolor="blue", alpha=0.1)


class Bravais(Lens):
    """
    Bravais lens, which has its image at the same place as its object.

    It changes the size of an image formed by another lens without moving it.
    See `raylens.two_lenses.bravais` for a pair of thin lenses.
    """

    def __init__(self, n_lens, m, t, z_object, vertex=0):
        """
        Create a Bravais lens in air.

        Args:
            n_lens (float): Refractive index of the lens material.
            m (float): Transverse magnification.
            t (float): Center thickness of the lens.
            z_object (float): Position of the object and the image relative to
                the front vertex.  It is positive (a virtual object) when the
                lens is in front of the image formed by another lens.
            vertex (float): Position of the front vertex on the optical axis.
        """
        phi1, phi2 = two_powers(m, z_object, t / n_lens, z_object - t)
        super().__init__(n_lens, divide(n_lens - 1, phi1), divide(1 - n_lens, phi2), t, vertex=vertex)


thorlabs_singlet_dict = {
    "LA1026": [1.5168, 3.1, np.inf, 1, 2, 64.17],
    "LA1036": [1.5168, 3.1, np.inf, 1.5, 3, 64.17],
    "LA1039": [1.5168, 4.7, np.inf, 1.5, 3, 64.17],
    "LA1116": [1.5168, 5.2, np.inf, 2.5, 6, 64.17],
    "LA1470": [1.5168, 6.2, np.inf, 2.3, 6, 64.17],
    "LA1222": [1.5168, 7.7, np.inf, 2.1, 6, 64.17],
    "LA1700": [1.5168, 15.5, np.inf, 1.8, 6, 64.17],
    "LA1576": [1.5168, 6.2, np.inf, 3.4, 9, 64.17],
    "LA1472": [1.5168, 10.3, np.inf, 2.5, 9, 64.17],
    "LA1540": [1.5168, 7.7, np.inf, 5.1, 12.7, 64.17],
    "LA1074": [1.5168, 10.3, np.inf, 4, 12.7, 64.17],
    "LA1560": [1.5168, 12.9, np.inf, 3.5, 12.7, 64.17],
    "LA1289": [1.5168, 15.5, np.inf, 3.2, 12.7, 64.17],
    "LA1304": [1.5168, 20.6, np.inf, 2.8, 12.7, 64.17],
    "LA1213": [1.5168, 25.8, np.inf, 2.6, 12.7, 64.17],
    "LA1207": [1.5168, 51.5, np.inf, 2.2, 12.7, 64.17],
    "LA1859": [1.5168, 10.3, np.inf, 7.1, 18, 64.17],
    "LA1270": [1.5168, 12.9, np.inf, 5.5, 18, 64.17],
    "LA1085": [1.5168, 15.5, np.inf, 4.7, 18, 64.17],
    "LA1119": [1.5168, 25.8, np.inf, 3.4, 18, 64.17],
    "LA1252": [1.5168, 13.1, np.inf, 11.7, 25, 64.17],
    "LA1255": [1.5168, 25.8, np.inf, 5.3, 25, 64.17],
    "LA1257": [1.5168, 38.6, np.inf, 4.1, 25, 64.17],
    "LA1251": [1.5168, 51.5, np.inf, 3.6, 25, 64.17],
    "LA1253": [1.5168, 103, np.inf, 2.8, 25, 64.17],
    "LA1951": [1.5168, 13.1, np.inf, 11.7, 25.4, 64.17],
    "LA1805": [1.5168, 15.5, np.inf, 8.6, 25.4, 64.17],
    "LA1027": [1.5168, 18, np.inf, 7.2, 25.4, 64.17],
    "LA1422": [1.5168, 20.6, np.inf, 6.4, 25.4, 64.17],
    "LA1131": [1.5168, 25.8, np.inf, 5.3, 25.4, 64.17],
    "LA1134": [1.5168, 30.9, np.inf, 4.7, 25.4, 64.17],
    "LA1608": [1.5168, 38.6, np.inf, 4.1, 25.4, 64.17],
    "LA1509": [1.5168, 51.5, np.inf, 3.6, 25.4, 64.17],
    "LA1986": [1.5168, 64.4, np.inf, 3.3, 25.4, 64.17],
    "LA1433": [1.5168, 77.3, np.inf, 3.1, 25.4, 64.17],
    "LA1229": [1.5168, 90.1, np.inf, 2.9, 25.4, 64.17],
    "LA1708": [1.5168, 103, np.inf, 2.8, 25.4, 64.17],
    "LA1461": [1.5168, 128.8, np.inf, 2.6, 25.4, 64.17],
    "LA1484": [1.5168, 154.5, np.inf, 2.5, 25.4, 64.17],
    "LA1172": [1.5168, 206, np.inf, 2.4, 25.4, 64.17],
    "LA1908": [1.5168, 257.5, np.inf, 2.3, 25.4, 64.17],
    "LA1978": [1.5168, 386.3, np.inf, 2.2, 25.4, 64.17],
    "LA1464": [1.5168, 515.1, np.inf, 2.2, 25.4, 64.17],
    "LA1254": [1.5168, 775.2, np.inf, 2.1, 25.4, 64.17],
    "LA1258": [1.5168, 1033.6, np.inf, 2.1, 25.4, 64.17],
    "LA1259": [1.5168, 1292, np.inf, 2.1, 25.4, 64.17],
    "LA1274": [1.5168, 20.6, np.inf, 9, 30, 64.17],
    "LA1102": [1.5168, 25.8, np.inf, 7.3, 30, 64.17],
    "LA1765": [1.5168, 38.6, np.inf, 5.5, 30, 64.17],
    "LA1031": [1.5168, 51.5, np.inf, 4.7, 30, 64.17],
    "LA1907": [1.5168, 77.3, np.inf, 3.1, 30, 64.17],
    "LA1541": [1.5168, 103, np.inf, 2.8, 30, 64.17],
    "LA1832": [1.5168, 128.8, np.inf, 2.6, 30, 64.17],
    "LA1419": [1.5168, 154.5, np.inf, 2.5, 30, 64.17],
    "LA1237": [1.5168, 257.5, np.inf, 2.3, 30, 64.17],
    "LA1401": [1.5168, 30.9, np.inf, 16.3, 50.8, 64.17],
    "LA1145": [1.5168, 38.6, np.inf, 12.5, 50.8, 64.17],
    "LA1050": [1.5168, 51.5, np.inf, 9.7, 50.8, 64.17],
    "LA1384": [1.5168, 64.4, np.inf, 8.2, 50.8, 64.17],
    "LA1417": [1.5168, 77.3, np.inf, 7.3, 50.8, 64.17],
    "LA1399": [1.5168, 90.1, np.inf, 6.7, 50.8, 64.17],
    "LA1979": [1.5168, 103, np.inf, 6.2, 50.8, 64.17],
    "LA1301": [1.5168, 128.8, np.inf, 5.5, 50.8, 64.17],
    "LA1256": [1.5168, 154.5, np.inf, 5.1, 50.8, 64.17],
    "LA1725": [1.5168, 206, np.inf, 4.6, 50.8, 64.17],
    "LA1380": [1.5168, 257.5, np.inf, 4.3, 50.8, 64.17],
    "LA1727": [1.5168, 386.3, np.inf, 3.8, 50.8, 64.17],
    "LA1779": [1.5168, 515.1, np.inf, 3.6, 50.8, 64.17],
    "LA1740": [1.5168, 43.8, np.inf, 24.2, 75, 64.17],
    "LA1238": [1.5168, 51.5, np.inf, 19.2, 75, 64.17],
    "LA1002": [1.5168, 77.3, np.inf, 12.7, 75, 64.17],
    "LA1353": [1.5168, 103, np.inf, 10.1, 75, 64.17],
    "LB1157": [1.5168, 9.9, -9.9, 2.4, 6, 64.17],
    "LB1406": [1.5168, 12, -12, 2.3, 6, 64.17],
    "LB1494": [1.5168, 11.7, -11.7, 3.6, 9, 64.17],
    "LB1212": [1.5168, 20.1, -20.1, 2.8, 9, 64.17],
    "LB1092": [1.5168, 14.6, -14.6, 4.7, 12.7, 64.17],
    "LB1450": [1.5168, 19.9, -19.9, 3.9, 12.7, 64.17],
    "LB1014": [1.5168, 25.2, -25.2, 3.4, 12.7, 64.17],
    "LB1258": [1.5168, 30.4, -30.4, 3.1, 12.7, 64.17],
    "LB1378": [1.5168, 40.7, -40.7, 2.8, 12.7, 64.17],
    "LB1844": [1.5168, 51.1, -51.1, 2.6, 12.7, 64.17],
    "LB1187": [1.5168, 102.6, -102.6, 2.2, 12.7, 64.17],
    "LB1761": [1.5168, 24.5, -24.5, 9, 25.4, 64.17],
    "LB1757": [1.5168, 29.5, -29.5, 7.7, 25.4, 64.17],
    "LB1811": [1.5168, 34.9, -34.9, 6.8, 25.4, 64.17],
    "LB1027": [1.5168, 40.1, -40.1, 6.1, 25.4, 64.17],
    "LB1471": [1.5168, 50.6, -50.6, 5.2, 25.4, 64.17],
    "LB1596": [1.5168, 61, -61, 4.7, 25.4, 64.17],
    "LB1901": [1.5168, 76.6, -76.6, 4.1, 25.4, 64.17],
    "LB1676": [1.5168, 102.4, -102.4, 3.6, 25.4, 64.17],
    "LB1904": [1.5168, 128.2, -128.2, 3.3, 25.4, 64.17],
    "LB1437": [1.5168, 154, -154, 3.1, 25.4, 64.17],
    "LB1294": [1.5168, 179.8, -179.8, 2.9, 25.4, 64.17],
    "LB1945": [1.5168, 205.6, -205.6, 2.8, 25.4, 64.17],
    "LB1056": [1.5168, 257.1, -257.1, 2.6, 25.4, 64.17],
    "LB1779": [1.5168, 308.6, -308.6, 2.5, 25.4, 64.17],
    "LB1391": [1.5168, 411.7, -411.7, 2.4, 25.4, 64.17],
    "LB1869": [1.5168, 514.7, -514.7, 2.3, 25.4, 64.17],
    "LB1475": [1.5168, 772.2, -772.2, 2.2, 25.4, 64.17],
    "LB1409": [1.5168, 1029.8, -1029.8, 2.2, 25.4, 64.17],
    "LB1723": [1.5168, 59.3, -59.3, 14.4, 50.8, 64.17],
    "LB1309": [1.5168, 75.2, -75.2, 11.8, 50.8, 64.17],
    "LB1630": [1.5168, 101.4, -101.4, 9.5, 50.8, 64.17],
    "LB1106": [1.5168, 127.4, -127.4, 8.1, 50.8, 64.17],
    "LB1374": [1.5168, 153.3, -153.3, 7.2, 50.8, 64.17],
    "LB1607": [1.5168, 179.1, -179.1, 6.6, 50.8, 64.17],
    "LB1199": [1.5168, 205, -205, 6.2, 50.8, 64.17],
    "LB1889": [1.5168, 256.6, -256.6, 5.5, 50.8, 64.17],
    "LB1917": [1.5168, 308.2, -308.2, 5.1, 50.8, 64.17],
    "LB1862": [1.5168, 411.3, -411.3, 4.6, 50.8, 64.17],
    "LB1909": [1.5168, 514.4, -514.4, 4.3, 50.8, 64.17],
    "LB1247": [1.5168, 772, -772, 3.8, 50.8, 64.17],
    "LB1859": [1.5168, 1029.5, -1029.5, 3.6, 50.8, 64.17],
    "LBF254-050": [1.5168, 30.06, -172, 6.5, 25.4, 64.17],
    "LBF254-075": [1.5168, 44.5, -289, 5, 25.4, 64.17],
    "LBF254-100": [1.5168, 60.02, -353.3, 4, 25.4, 64.17],
    "LBF254-150": [1.5168, 89.35, -570.49, 4, 25.4, 64.17],
    "LBF254-200": [1.5168, 121.5, -684.5, 4, 25.4, 64.17],
    "LC1906": [1.5168, -13.9, np.inf, 2, 9, 64.17],
    "LC1054": [1.5168, -12.9, np.inf, 3, 12.7, 64.17],
    "LC1060": [1.5168, -15.4, np.inf, 3, 12.7, 64.17],
    "LC1439": [1.5168, -25.7, np.inf, 3.5, 12.7, 64.17],
    "LC1259": [1.5168, -25.7, np.inf, 3.5, 25, 64.17],
    "LC1258": [1.5168, -38.6, np.inf, 3.5, 25, 64.17],
    "LC1254": [1.5168, -51.5, np.inf, 4, 25, 64.17],
    "LC1715": [1.5168, -25.7, np.inf, 3.5, 25.4, 64.17],
    "LC1582": [1.5168, -38.6, np.inf, 3.5, 25.4, 64.17],
    "LC1120": [1.5168, -51.5, np.inf, 4, 25.4, 64.17],
    "LC1315": [1.5168, -38.6, np.inf, 3.5, 50.8, 64.17],
    "LC1093": [1.5168, -51.5, np.inf, 4, 50.8, 64.17],
    "LC1611": [1.5168, -77.2, np.inf, 4, 50.8, 64.17],
    "LD2746": [1.7847, -9.7, 9.7, 1.5, 6, 25.68],
    "LD2568": [1.7847, -14.4, 14.4, 2, 9, 25.68],
    "LD2060": [1.7847, -24, 24, 3, 12.7, 25.68],
    "LD1357": [1.7847, -52.1, 52.1, 3.5, 12.7, 25.68],
    "LD2297": [1.5168, -39.6, 39.6, 3, 25.4, 64.17],
    "LD1464": [1.5168, -52, 52, 3, 25.4, 64.17],
    "LD1170": [1.5168, -77.9, 77.9, 3.5, 25.4, 64.17],
    "LD1613": [1.5168, -103.7, 103.7, 4, 25.4, 64.17],
    "LE1156": [1.5168, 40.6, 106.9, 3.3, 25.4, 64.17],
    "LE1104": [1.5168, 49.1, 131.6, 3.1, 25.4, 64.17],
    "LE1202": [1.5168, 66.2, 182.2, 2.8, 25.4, 64.17],
    "LE1929": [1.5168, 100.9, 288.2, 2.5, 25.4, 64.17],
    "LE1076": [1.5168, 30.3, 65.8, 9.7, 50.8, 64.17],
    "LE1418": [1.5168, 47.9, 119.3, 7.3, 50.8, 64.17],
    "LE1015": [1.5168, 65.2, 171.6, 6.2, 50.8, 64.17],
    "LE1613": [1.5168, 82.5, 224.7, 5.5, 50.8, 64.17],
    "LE1985": [1.5168, 100.1, 279.1, 5.1, 50.8, 64.17],
    "LF1547": [1.5168, 100, 43.1, 3, 25.4, 64.17],
    "LF1097": [1.5168, 100, 50.2, 3, 25.4, 64.17],
    "LF1015": [1.5168, 250, 95.1, 3, 25.4, 64.17],
    "LF1544": [1.5168, 250, 112.5, 3, 25.4, 64.17],
    "LF1988": [1.5168, 250, 126.3, 3, 25.4, 64.17],
    "LF1141": [1.5168, 500, 253.2, 3, 25.4, 64.17],
    "LF1822-A": [1.5168, 100, 33.7, 3, 25.4, 64.17],
    "LF1547-A": [1.5168, 100, 43.1, 3, 25.4, 64.17],
    "LF1097-A": [1.5168, 100, 50.2, 3, 25.4, 64.17],
    "LF1015-A": [1.5168, 250, 95.1, 3, 25.4, 64.17],
    "LF1544-A": [1.5168, 250, 112.5, 3, 25.4, 64.17],
    "LF1988-A": [1.5168, 250, 126.3, 3, 25.4, 64.17],
    "LF1141-A": [1.5168, 500, 253.2, 3, 25.4, 64.17],
    "LF1822-B": [1.5168, 100, 33.7, 3, 25.4, 64.17],
    "LF1547-B": [1.5168, 100, 43.1, 3, 25.4, 64.17],
    "LF1097-B": [1.5168, 100, 50.2, 3, 25.4, 64.17],
    "LF1015-B": [1.5168, 250, 95.1, 3, 25.4, 64.17],
    "LF1544-B": [1.5168, 250, 112.5, 3, 25.4, 64.17],
    "LF1988-B": [1.5168, 250, 126.3, 3, 25.4, 64.17],
    "LF1141-B": [1.5168, 500, 253.2, 3, 25.4, 64.17],
    "LF1822-C": [1.5168, 100, 33.7, 3, 25.4, 64.17],
    "LF1547-C": [1.5168, 100, 43.1, 3, 25.4, 64.17],
    "LF1097-C": [1.5168, 100, 50.2, 3, 25.4, 64.17],
    "LF1015-C": [1.5168, 250, 95.1, 3, 25.4, 64.17],
    "LF1544-C": [1.5168, 250, 112.5, 3, 25.4, 64.17],
    "LF1988-C": [1.5168, 250, 126.3, 3, 25.4, 64.17],
    "LF1141-C": [1.5168, 500, 253.2, 3, 25.4, 64.17],
}


class Thorlabs(Lens):
    """Simple way to create a Thorlabs singlet."""

    def __init__(self, name, vertex=0):
        """Initialize a new lens for a specific Thorlabs lens.

        Plano-convex all start with 'LA'

        Args:
            name     - catalog name of the lens
            vertex   - location of front vertex of the lens    [mm]

            name (str): Catalog part name.
            vertex (Any): Vertex location on the optical axis.

        Returns:
            lens object that minimizes spherical and comatic
        """
        if name not in thorlabs_singlet_dict:
            raise ValueError("no Thorlabs lens named '%s', see thick.thorlabs_singlet_dict" % name)
        n, r1, r2, t, D, abbe = thorlabs_singlet_dict[name]
        super().__init__(n, r1, r2, t, D=D, abbe=abbe, vertex=vertex)

        self.name = name

    def description(self):
        """Return the shape of the lens in words."""
        shapes = {
            "LA": "plano-convex",
            "LB": "biconvex",
            "LBF": "best form",
            "LC": "plano-concave",
            "LD": "biconcave",
            "LE": "positive meniscus",
            "LF": "negative meniscus",
        }
        return shapes[self.name[:3] if self.name.startswith("LBF") else self.name[:2]]

    @staticmethod
    def list():
        """Print the name, focal length, diameter, and shape of every lens."""
        for name in thorlabs_singlet_dict:
            lens = Thorlabs(name)
            print("%-10s f=%6.0fmm D=%5.1fmm %s" % (name, lens.EFL(), lens.D, lens.description()))

    @staticmethod
    def draw_catalog(names):
        """
        Draw lenses next to each other, with their name, shape, diameter, and focal length.

        All lenses have the same scale.

        Args:
            names: names of the lenses, or the start of the names such as "LD"
        """
        if isinstance(names, str):
            names = [name for name in thorlabs_singlet_dict if name.startswith(names)]
        lenses = [Thorlabs(name) for name in names]
        if not lenses:
            raise ValueError("no Thorlabs lenses to draw, see thick.thorlabs_singlet_dict")

        axis = plt.gca()
        largest = max(lens.D for lens in lenses)
        gap = 0.25 * largest
        z = 0
        for lens in lenses:
            left, right = lens.polygon().get_extents().intervalx
            lens.vertex = z - left
            lens.draw(axis)
            label = "%s, %s\nD=%.1f mm, f=%.0f mm" % (lens.name, lens.description(), lens.D, lens.EFL())
            plt.text(z + (right - left) / 2, -0.55 * largest, label, rotation=90, ha="center", va="top", fontsize=8)
            z += right - left + gap
        plt.xlim(-gap, z)
        plt.ylim(-0.52 * largest, 0.52 * largest)
        axis.set_aspect("equal")
        axis.set_xticks([])
        plt.ylabel("y (mm)")
