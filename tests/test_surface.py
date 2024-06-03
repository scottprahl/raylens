import unittest
import numpy as np
from raylens import surface

class TestSpherical(unittest.TestCase):
    
    def setUp(self):
        self.surface = surface.Spherical(n_before=1.0, n_after=1.5, R=10, vertex=0)
    
    def test_initialization(self):
        self.assertEqual(self.surface.vertex, 0)
        self.assertEqual(self.surface.R, 10)
        self.assertEqual(self.surface.mu, 1.0 / 1.5)
        self.assertEqual(self.surface.n_i, 1.0)
        self.assertEqual(self.surface.n_t, 1.5)

    def test_str(self):
        expected = "vertex = 0.000, radius = 10.000, center = 10.000"
        self.assertEqual(str(self.surface), expected)
    
    def test_on_surface(self):
        self.assertTrue(self.surface.on_surface(0, 0, 10))
        self.assertFalse(self.surface.on_surface(1, 1, 1))

    def test_normal(self):
        u, v, w = self.surface.normal(0, 0, 10, draw=False)
        self.assertAlmostEqual(u, 0.0)
        self.assertAlmostEqual(v, 0.0)
        self.assertAlmostEqual(w, 1.0)
        u, v, w = self.surface.normal(0, 0, -10, draw=False)
        self.assertAlmostEqual(u, 0.0)
        self.assertAlmostEqual(v, 0.0)
        self.assertAlmostEqual(w, -1.0)

    def test_power(self):
        self.assertAlmostEqual(self.surface.power(), 0.05)

    def test_EFL(self):
        self.assertAlmostEqual(self.surface.EFL(), 20.0)

    def test_BFL(self):
        self.assertAlmostEqual(self.surface.BFL(), 30.0)

    def test_FFL(self):
        self.assertAlmostEqual(self.surface.FFL(), -20.0)

    def test_image_distance(self):
        z_object = 40.0
        z_image = self.surface.image_distance(z_object)
        self.assertAlmostEqual(z_image, 20.0)

    def test_object_distance(self):
        z_image = 12.0
        z_object = self.surface.object_distance(z_image)
        self.assertAlmostEqual(z_object, 40.0/3)

    def test_transverse_magnification(self):
        z_object = 40.0
        tm = self.surface.transverse_magnification(z_object)
        self.assertAlmostEqual(tm, 1/3)

    def test_axial_magnification(self):
        z_object = 40.0
        am = self.surface.axial_magnification(z_object)
        self.assertAlmostEqual(am, 1/6)

    def test_refract(self):
        y = 5.0
        u = 0.1
        u_prime = self.surface.refract(y, u)
        self.assertAlmostEqual(u_prime, -0.1)

    def test_refract_and_move(self):
        y = 5.0
        u = 0.1
        d = 10.0
        y_prime, u_prime = self.surface.refract_and_move(y, u, d)
        self.assertAlmostEqual(y_prime, 4)
        self.assertAlmostEqual(u_prime, -0.1)

#     def test_aberrations(self):
#         y_axial = 2.0
#         u_axial = 0.1
#         y_chief = 4.0
#         u_chief = 0.2
#         aberrations = self.surface.aberrations(y_axial, u_axial, y_chief, u_chief)
#         self.assertEqual(len(aberrations), 5)

if __name__ == '__main__':
    unittest.main()
