"""
Two separated lenses.

- `Pair` combines two lens objects from `raylens.thin` or `raylens.thick`.  It
  has the same methods as a single lens, including the third-order aberrations
  and color.  Either lens may itself be a `Pair`, to make a triplet.
- The functions are for thin lenses, and only need the focal lengths `f1` and
  `f2` and the distance `d` between the lenses.  They return first-order
  properties such as the focal length and the image distance.

Conventions:
    - Lengths are in mm, and powers are in diopters.
    - Cardinal points are returned in a coordinate frame referenced to the
      first lens.
    - Sign conventions follow standard paraxial thin-lens formulas used by the
      package.

Examples:
    Make an achromatic doublet from two lens objects::

        import numpy as np
        from raylens import thick, two_lenses

        crown = thick.Lens(1.5168, 44.8, -44.8, 6.0, abbe=64.17)
        flint = thick.Lens(1.6200, -44.8, -814.0, 2.5, abbe=36.37, vertex=6.0)
        pair = two_lenses.Pair(crown, flint)
        print(pair.EFL(), pair.LchC(-np.inf, 10.0))
        print(pair.aberrations(-np.inf, 10.0, 2.0))

    Make a pair from two focal lengths, and draw an object and its image::

        pair = two_lenses.Pair.from_focal_lengths(100.0, 75.0, 30.0)
        pair.draw_object_image(-400.0, 10.0)

    Compute effective focal length and principal-plane spacing::

        from raylens import two_lenses

        f1, f2, d = 100.0, 75.0, 30.0
        print(two_lenses.power(f1, f2, d))
        print(two_lenses.EFL(f1, f2, d))
        print(two_lenses.hiatus(f1, f2, d))

    Solve image location and magnification for a given object::

        z_object = -400.0
        z_image = two_lenses.image_distance(f1, f2, d, z_object)
        m_t = two_lenses.transverse_magnification(f1, f2, d, z_object)
        m_a = two_lenses.axial_magnification(f1, f2, d, z_object)
        print(z_image, m_t, m_a)

    Change the size of an image, but not its position::

        f1, f2 = two_lenses.bravais(m=1.5, d=20.0, z_object=100.0)
        print(f1, f2, two_lenses.image_distance(f1, f2, 20.0, 100.0))

    Retrieve the six cardinal points::

        pts = two_lenses.cardinal_points(f1, f2, d)
        print(pts)
"""

import matplotlib.pyplot as plt
import numpy as np

from raylens import thin
from raylens._paraxial_math import add_powers, conjugate, divide, magnification, two_powers
from raylens._third_order import ThirdOrder

__all__ = [
    "Pair",
    "power",
    "EFL",
    "BFL",
    "FFL",
    "hiatus",
    "cardinal_points",
    "image_distance",
    "object_distance",
    "transverse_magnification",
    "axial_magnification",
    "bravais",
]


class Pair(ThirdOrder):
    """
    Two lenses on the same axis.

    Distances are measured from the front vertex of the first lens, and so is
    the height of the axial ray for third-order aberrations.  The pair uses the
    lens objects, so it changes when one of them is moved.
    """

    def __init__(self, front, back):
        """
        Combine two lenses, which have positions and may have any index around them.

        Args:
            front: first lens, from `raylens.thin` or `raylens.thick`, or another pair
            back:  second lens
        """
        if front.n_after != back.n_before:
            raise ValueError("The index behind the first lens must be the index in front of the second lens")
        self.front = front
        self.back = back
        if self.separation() < 0:
            raise ValueError("The second lens must be behind the first lens")

    @classmethod
    def from_focal_lengths(cls, f1, f2, d, vertex=0):
        """
        Create a pair of thin lenses in air.

        Args:
            f1 (float): Focal length of the first lens [mm].
            f2 (float): Focal length of the second lens [mm].
            d (float): Distance between the lenses [mm].
            vertex (float): Position of the first lens on the optical axis [mm].
        """
        return cls(thin.Simple(f1, vertex=vertex), thin.Simple(f2, vertex=vertex + d))

    @classmethod
    def bravais(cls, m, d, z_object, vertex=0):
        """
        Create a pair that changes the size of an image without moving it.

        Args:
            m (float): Transverse magnification [-].
            d (float): Distance between the lenses [mm].
            z_object (float): Position of the object and the image relative to the first lens [mm].
            vertex (float): Position of the first lens on the optical axis [mm].
        """
        return cls.from_focal_lengths(*bravais(m, d, z_object), d, vertex=vertex)

    @property
    def vertex(self):
        """Return the position of the front vertex of the first lens [mm]."""
        return self.front.vertex

    @property
    def t(self):
        """Return the distance from the first to the last vertex [mm]."""
        return self.back.vertex + self.back.t - self.front.vertex

    @property
    def n_before(self):
        """Return the index in front of the pair."""
        return self.front.n_before

    @property
    def n_after(self):
        """Return the index behind the pair."""
        return self.back.n_after

    @property
    def _has_exact_rays(self):
        """Return whether both lenses are thick enough for exact rays."""
        # pylint: disable=protected-access
        return self.front._has_exact_rays and self.back._has_exact_rays

    def separation(self):
        """Return the distance from the back of the first lens to the front of the second lens [mm]."""
        return self.back.vertex - self.front.vertex - self.front.t

    def _surfaces(self):
        """Return all surfaces in the order in which light reaches them."""
        # pylint: disable=protected-access
        return [*self.front._surfaces(), *self.back._surfaces()]

    def _dispersions(self):
        """Return the dispersion divided by the index, in front of, between, and behind the surfaces."""
        # pylint: disable=protected-access
        return [*self.front._dispersions(), *self.back._dispersions()[1:]]

    def _matrix(self):
        """Return the elements of the matrix from the first to the last vertex."""
        # pylint: disable=protected-access
        a1, b1, c1, d1 = self.front._matrix()
        a2, b2, c2, d2 = self.back._matrix()
        t = self.separation() / self.front.n_after
        # sums that should be zero, such as the power of an afocal pair, are exactly zero
        return (
            add_powers(a2 * a1, a2 * t * c1, b2 * c1),
            a2 * b1 + (a2 * t + b2) * d1,
            add_powers(c2 * a1, c2 * t * c1, d2 * c1),
            add_powers(c2 * b1, c2 * t * d1, d2 * d1),
        )

    def power(self):
        """Return the optical power [diopters]."""
        return -1000 * self._matrix()[2]

    def EFL(self):
        """Return the effective focal length [mm]."""
        return divide(1, -self._matrix()[2])

    def BFL(self):
        """Return the back focal length, from the last vertex [mm]."""
        a, _, c, _ = self._matrix()
        return divide(self.n_after * a, -c)

    def FFL(self):
        """Return the front focal length, from the first vertex [mm]."""
        _, _, c, d = self._matrix()
        # subtracting from zero avoids -0.0
        return 0.0 - divide(self.n_before * d, -c)

    def hiatus(self):
        """Return the distance between the principal planes [mm]."""
        _, _, pp1, pp2, _, _ = self.cardinal_points()
        return pp2 - pp1

    def cardinal_points(self):
        """
        Return the positions of the cardinal points on the optical axis [mm].

        Returns:
            [Front focal point, first vertex, first principal plane,
            second principal plane, last vertex, back focal point]
        """
        a, _, c, d = self._matrix()
        pp1 = divide(self.n_before * (1 - d), -c)
        pp2 = self.t - divide(self.n_after * (1 - a), -c)
        return np.array([self.FFL(), 0, pp1, pp2, self.t, self.t + self.BFL()]) + self.vertex

    def image_distance(self, z_object):
        """
        Return the position of the image relative to the first vertex [mm].

        Args:
            z_object:  object distance from the first vertex  [mm]
        """
        return self.t + self.n_after * conjugate(*self._matrix(), -z_object / self.n_before)

    def object_distance(self, z_image):
        """
        Return the position of the object relative to the first vertex [mm].

        Args:
            z_image:   image distance from the first vertex   [mm]
        """
        a, b, c, d = self._matrix()
        return -self.n_before * conjugate(d, b, c, a, (z_image - self.t) / self.n_after)

    def transverse_magnification(self, z_object):
        """
        Return the height of the image divided by the height of the object [-].

        Args:
            z_object:  object distance from the first vertex  [mm]
        """
        _, _, c, d = self._matrix()
        return magnification(c, d, -z_object / self.n_before)

    def axial_magnification(self, z_object):
        """
        Return how far the image moves divided by how far the object moves [-].

        Args:
            z_object:  object distance from the first vertex  [mm]
        """
        return self.n_after / self.n_before * self.transverse_magnification(z_object) ** 2

    def draw(self, axis):
        """
        Draw both lenses.

        Args:
            axis (matplotlib.axes.Axes): Matplotlib axis to draw on.
        """
        self.front.draw(axis)
        self.back.draw(axis)

    def draw_object_image(self, z_object, y_object):
        """
        Draw the lenses, and paraxial rays from an object to its image.

        The colors are the same as for a single lens: green rays start on the
        axis, and blue and red rays start at the top of the object.  Dotted
        lines lead to a virtual image.

        Args:
            z_object (float): Object distance from the first vertex, which is negative [mm].
            y_object (float): Height of the object [mm].
        """
        if not -np.inf < z_object < 0:
            raise ValueError("The object must be at a finite distance in front of the lenses")
        z = [s.vertex for s in self._surfaces()]
        z_start = self.vertex + z_object
        z_image = self.vertex + self.image_distance(z_object)
        is_real = np.isfinite(z_image) and z_image > z[-1]
        z_end = z_image if is_real else z[-1] + self.t - z_object / 2

        first = self.front
        while isinstance(first, Pair):
            first = first.front
        slopes = [(0, -first.D / 2 / z_object, "green"), (y_object, 0, "blue"), (y_object, y_object / z_object, "red")]

        _, axis = plt.subplots()
        for y, u, color in slopes:
            heights, z_last = [y], z_start
            for s in self._surfaces():
                y = y + u * (s.vertex - z_last)
                u, z_last = s.refract(y, u), s.vertex
                heights.append(y)
            axis.plot([z_start, *z, z_end], [*heights, y + u * (z_end - z_last)], color=color)
            if np.isfinite(z_image) and not is_real:
                axis.plot([z_last, z_image], [y, y + u * (z_image - z_last)], color=color, linestyle=":")

        self.draw(axis)
        axis.axhline(0, color="black", linestyle="-.")
        axis.set_xlabel("Position along Optical Axis [mm]")
        axis.set_ylabel("Height above Optical Axis [mm]")
        axis.set_title("f=%.0fmm" % self.EFL())


def _matrix(f1, f2, d):
    """Return the elements of the matrix from the first to the second lens."""
    return 1 - d / f1, d, -_power(f1, f2, d), 1 - d / f2


def _power(f1, f2, d):
    """Return the power [1/mm]."""
    phi1 = 1 / f1
    phi2 = 1 / f2
    return add_powers(phi1, phi2, -d * phi1 * phi2)


def power(f1, f2, d):
    """
    Effective power of two thin lenses.

    Args:
        f1:  focal length of first lens  [mm]
        f2:  focal length of second lens [mm]
        d:   separation between lenses   [mm]

    Returns:
        power of the lens combination [diopters]
    """
    return 1000 * _power(f1, f2, d)


def EFL(f1, f2, d):
    """
    Effective focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        effective focal length of both lenses  [mm]
    """
    return divide(1, _power(f1, f2, d))


def BFL(f1, f2, d):
    """
    Back focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        back focal length from second lens     [mm]
    """
    return divide(1 - d / f1, _power(f1, f2, d))


def FFL(f1, f2, d):
    """
    Front focal length of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        front focal length from first lens     [mm]
    """
    return -divide(1 - d / f2, _power(f1, f2, d))


def hiatus(f1, f2, d):
    """
    Hiatus or distance between principal planes of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        separation between principal planes    [mm]
    """
    _, _, pp1, pp2, _, _ = cardinal_points(f1, f2, d)
    return pp2 - pp1


def cardinal_points(f1, f2, d):
    """
    Cardinal points relative to first of two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]

    Returns:
        [Front focal point, front face of lens, first principal plane,
        second principal plane, back face of lens, back focal point]
    """
    phi = _power(f1, f2, d)
    pp1 = divide(d / f2, phi)
    pp2 = d - divide(d / f1, phi)
    return [FFL(f1, f2, d), 0, pp1, pp2, d, d + BFL(f1, f2, d)]


def image_distance(f1, f2, d, z_object):
    """
    Image location of an object passing through two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_object:  location of object          [mm]

    Returns:
        image position relative to first lens  [mm]
    """
    return d + conjugate(*_matrix(f1, f2, d), -z_object)


def object_distance(f1, f2, d, z_image):
    """
    Object location of an image created through two thin lenses.

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_image:   location of image           [mm]

    Returns:
        object position relative to first lens [mm]
    """
    a, b, c, dd = _matrix(f1, f2, d)
    return -conjugate(dd, b, c, a, z_image - d)


def transverse_magnification(f1, f2, d, z_object):
    """
    Transverse magnification of an object passing through a lens (paraxial).

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_object:  location of object          [mm]

    Returns:
        transverse magnification of image      [-]
    """
    _, _, c, dd = _matrix(f1, f2, d)
    return magnification(c, dd, -z_object)


def axial_magnification(f1, f2, d, z_object):
    """
    Axial magnification of an object passing through a lens (paraxial).

    Args:
        f1:        focal length of first lens  [mm]
        f2:        focal length of second lens [mm]
        d:         separation between lenses   [mm]
        z_object:  location of object          [mm]

    Returns:
        axial magnification of image           [-]
    """
    return transverse_magnification(f1, f2, d, z_object) ** 2


def bravais(m, d, z_object):
    """
    Focal lengths of a Bravais system, which has its image at the same place as its object.

    The object is usually the image formed by another lens.  It is virtual
    (z_object > 0) when the Bravais system is in front of that image.
    See Smith, Modern Optical Engineering, section 13.9.

    Args:
        m:         transverse magnification    [-]
        d:         separation between lenses   [mm]
        z_object:  location of object and image relative to first lens  [mm]

    Returns:
        f1, f2:    focal lengths of the first and second lens  [mm]
    """
    phi1, phi2 = two_powers(m, z_object, d, z_object - d)
    return divide(1, phi1), divide(1, phi2)
