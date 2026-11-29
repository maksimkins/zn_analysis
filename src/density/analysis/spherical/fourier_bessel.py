import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import spherical_jn


def dirichlet_boundary_conditions(radius: float, l_max: int, n_radial: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Returns wavenumbers and squared norms indexed by degree and radial mode

    Radius is in angstroms. 
    Wavenumbers are in inverse angstroms.
    Squared norms are in cubic angstroms. 
    Column zero is the first positive mode.
    """
    if not np.isfinite(radius) or radius <= 0: raise ValueError("radius must be finite and positive.")
    if isinstance(l_max, (bool, np.bool_)) or not isinstance(l_max, (int, np.integer)) or l_max < 0: raise ValueError("l_max must be a nonnegative integer.")
    if isinstance(n_radial, (bool, np.bool_)) or not isinstance(n_radial, (int, np.integer)) or n_radial < 1: raise ValueError("n_radial must be a positive integer.")

    l_max, n_radial = int(l_max), int(n_radial)
    roots = np.empty((l_max + 1, n_radial), dtype=np.float64)
    degree_roots = np.pi * np.arange(1, n_radial + l_max + 1)
    roots[0] = degree_roots[:n_radial]
    for degree in range(1, l_max + 1):
        degree_roots = np.array([
            # there is a property where we can find the root in the interval of toots of previous degree
            # finding root of the spherical Bessel function of the given degree between two consecutive roots of the previous degree
            brentq(lambda x: spherical_jn(degree, x), lower, upper) for lower, upper in zip(degree_roots[:-1], degree_roots[1:])
        ])
        roots[degree] = degree_roots[:n_radial]

    next_degrees = np.arange(1, l_max + 2)[:, None]
    squared_norms = (radius**3 / 2) * spherical_jn(next_degrees, roots)**2
    return roots / radius, squared_norms


def evaluate_radial_basis(radii: NDArray[np.float64], wavenumbers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate j_l(k_ln r), indexed by radius, degree, and radial.

    Radii are a one-dimensional array in angstroms. 
    Wavenumbers are indexed by degree and radial mode. 
    The returned values use the unscaled radial basis.
    """
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii < 0): raise ValueError("radii must be a one-dimensional array of finite nonnegative values.")
    if wavenumbers.ndim != 2 or not wavenumbers.size: raise ValueError("wavenumbers must be a nonempty array indexed by degree and radial mode.")
    if not np.isfinite(wavenumbers).all() or np.any(wavenumbers <= 0): raise ValueError("wavenumbers must be finite and positive.")

    degrees = np.arange(wavenumbers.shape[0])[:, None]
    arguments = radii[:, None, None] * wavenumbers

    return spherical_jn(degrees, arguments)
