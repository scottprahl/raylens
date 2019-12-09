# pylint: disable=invalid-name
# pylint: disable=line-too-long
# pylint: disable=too-many-locals
# pylint: disable=too-many-arguments

"""
Useful routines for individual spherical surfaces

    Use like this
        import pyparaxial.one_surface

Todo:
    lots of testing
    documentation


Scott Prahl
Nov 2019
"""

__all__ = [
    'power',
    'EFL',
    'BFL',
    'FFL',
    'image_distance',
    'object_distance',
    'transverse_magnification',
    'axial_magnification',
    'refracted',
    'refract_and_move',
    'aberrations'
]

import numpy as np

def power(n_i, n_t, R):
    """
    Optical power of spherical lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        optical power of surface [diopters]
    """
    return (n_t - n_i) / R


def EFL(n_i, n_t, R):
    """
    Effective focal length of spherical lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        optical power of surface [diopters]
    """
    return 1/power(n_i, n_t, R)


def BFL(n_i, n_t, R):
    """
    Back focal length of a lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        back focal length [m]
    """
    phi = power(n_i, n_t, R)
    return n_t/phi


def FFL(n_i, n_t, R):
    """
    Front focal length of a lens surface
    args:
        n_i - refractive index of medium from which light hits surface
        n_t - refractive index of medium from which light leaves surface
        R   - radius of curvature of surface [m]
    returns
        front focal length [m]
    """
    phi = power(n_i, n_t, R)
    return -n_i/phi


def image_distance(n_i, n_t, R, z_object):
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
    phi = power(n_i, n_t, R)
    return n_t/(n_i/z_object + phi)


def object_distance(n_i, n_t, R, z_image):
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
    phi = power(n_i, n_t, R)
    return n_i/(n_t/z_image - phi)


def transverse_magnification(n_i, n_t, R, z_object):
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
    z_image = image_distance(n_i, n_t, R, z_object)
    return (z_image/n_t)/(z_object/n_i)


def axial_magnification(n_i, n_t, R, z_object):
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
    z_image = image_distance(n_i, n_t, R, z_object)
    return (z_image**2/n_t)/(z_object**2/n_i)


def refracted(n_i, n_t, R, y, u):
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
    u_prime = (n_i*u - y*(n_t-n_i)/R) / n_t
    return u_prime


def refract_and_move(n_i, n_t, R, y, u, d):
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
    u_prime = (n_i*u - y*(n_t-n_i)/R) / n_t
    y_prime = y + u_prime*d
    return y_prime, u_prime


def aberrations(n_i, n_t, R, y_axial, u_axial, y_chief, u_chief):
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
    c = 1/R
    inv = n_i * (y_chief*u_axial - y_axial*u_chief)
#    print("inv =%.5f" % inv)
    u_axial_prime = refracted(n_i, n_t, R, y_axial, u_axial)
    u_chief_prime = refracted(n_i, n_t, R, y_chief, u_chief)
    
    i_axial = c * y_axial + u_axial
    i_chief = c * y_chief + u_chief

#     print(" y-axial  u_axial  i_axial    y_chief  u_chief  i_chief")
#     print("%8.4g %8.4g %8.4g  %8.4g %8.4g %8.4g"%(y_axial,u_axial,i_axial,y_chief,u_chief,i_chief))
#     print("%8.4g %8.4g %8.4g  %8.4g %8.4g %8.4g"%(y_axial,u_axial_prime,i_axial,y_chief,u_chief_prime,i_chief))
# 
#     S_axial = n_i * y_axial * (n_i/n_t-1) * (u_axial_prime + i_axial)
#     B_axial = S_axial * i_axial**2
#     S_chief = n_i * y_chief * (n_i/n_t-1) * (u_chief_prime + i_chief)
#     C_chief = S_axial * i_chief**2
#     F_axial = S_axial * i_axial * i_chief
#     
#     print("B_axial=%.5f" % B_axial)
#     print("F_axial=%.5f" % F_axial)
#     print("C_chief=%.5f" % C_chief)

    factor = n_i*(n_t-n_i)/(2*n_t*inv)
    B_axial = factor * y_axial * (u_axial_prime + i_axial)
    B_chief = factor * y_chief * (u_chief_prime + i_chief)

    tsc = B_axial * i_axial**2
    cc = B_axial * i_axial*i_chief
    tac = B_axial * i_chief**2 
    tpc = -(n_i-n_t)*c*inv/(2*n_i*n_t) 
    dc = B_chief*i_axial*i_chief+0.5*(u_chief_prime**2-u_chief**2)
    return np.array([tsc, cc, tac, tpc, dc])


def net_aberration(n, R, y_axial, u_axial, y_chief, u_chief, seidel=False):
    """
    Paraxial angle of ray exiting  of the image by an object created by spherical surface
    args:
        n        - refractive index of transmitted medium
        R        - radius of curvature of surface          [m]
        y_axial  - axial ray height at surface             [m]
        u_axial  - axial ray angle at surface              [radians]
        y_chief  - chief ray height at surface             [m]
        u_chief  - chief ray angle at surface              [radians]
    returns
        Smith aberrations [tsc,cc,tac,tpc,dc]              [m]
    """
    
    tsc = 0
    cc = 0
    tac = 0
    tpc = 0
    dc = 0
    inv = n[0] * (y_chief[1]*u_axial[1] - y_axial[1]*u_chief[1])
    
    for i in range(1,len(n)-1):
        c = 1/R[i]
        n_i = n[i-1]
        n_t = n[i]
        
        i_axial = c * y_axial[i] + u_axial[i]
        i_chief = c * y_chief[i] + u_chief[i]

        factor = n_i*(n_t-n_i)/(2*n_t*inv)
        B_axial = factor * y_axial[i] * (u_axial[i+1] + i_axial)
        B_chief = factor * y_chief[i] * (u_chief[i+1] + i_chief)

        tsc += B_axial * i_axial**2
        cc += B_axial * i_axial*i_chief
        tac += B_axial * i_chief**2 
        tpc += -(n_i-n_t)*c*inv/(2*n_i*n_t) 
        dc += B_chief*i_axial*i_chief+0.5*(u_chief[i+1]**2-u_chief[i]**2)

    a = np.array([tsc, cc, tac, tpc, dc])*y_chief[-1]
    if seidel:
        return -2*n[-1]*u_axial[-1]*a
    return a


def raytrace(n, R, d, y_object, u_object):
    """
    Paraxial angle of ray exiting  of the image by an object created by spherical surface
    args:
        n        - refractive index of transmitted medium
        R        - radius of curvature of surface          [m]
        y_axial  - axial ray height at surface             [m]
        u_axial  - axial ray angle at surface              [radians]
        y_chief  - chief ray height at surface             [m]
        u_chief  - chief ray angle at surface              [radians]
    returns
        Smith aberrations [tsc,cc,tac,tpc,dc]              [m]
    """

    u = np.zeros_like(R)
    y = np.zeros_like(R)
    
    # set up the object point
    u[0] = u_object
    y[0] = y_object

    # just move to the first surface from the object surface
    y[1] = y[0] + u[0] * d[0]
    u[1] = u[0]
    
    last_surface = len(R)-1
    first_surface = 1
    for i in range(1, len(R)-1): 
        y[i+1],u[i+1] = refract_and_move(n[i-1],n[i],R[i],y[i],u[i],d[i])

    return y,u