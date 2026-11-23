import numpy as np
from numpy.typing import NDArray
from scipy.special import sph_harm_y_all, spherical_jn


def project_shell_samples_to_harmonics(
    density: NDArray[np.floating | np.complexfloating | np.integer],
    theta: NDArray[np.floating | np.integer],
    phi: NDArray[np.floating | np.integer],
    solid_angle_deltas: NDArray[np.floating | np.integer],
    l_max: int,
) -> dict[tuple[int, int], complex]:
    """Return complex coefficients keyed by (degree, order).

    Inputs are one-dimensional arrays on the same shell. 
    The density argument accepts real map samples at fixed radius or complex Fourier samples at fixed angular wavenumber. 
    Fourier samples must already be on the shell.
    Angles are in radians (theta is polar, phi is azimuth).
    Solid-angle deltas are in steradians.
    l_max is the highest harmonic degree to include.
    """
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    solid_angle_deltas = np.asarray(solid_angle_deltas, dtype=np.float64)
    density = np.asarray(density, dtype=np.complex128)

    if density.ndim != 1 or density.size == 0: raise ValueError("Expected a nonempty one-dimensional shell.")
    if any(values.shape != density.shape for values in (theta, phi, solid_angle_deltas)): raise ValueError("Density, angles, and solid-angle deltas must have matching shapes.")
    if not all(np.isfinite(values).all() for values in (density, theta, phi, solid_angle_deltas)): raise ValueError("Shell inputs must be finite.")
    if np.any(solid_angle_deltas < 0) or not np.any(solid_angle_deltas > 0): raise ValueError("Solid-angle deltas must be nonnegative with at least one positive delta.")
    if isinstance(l_max, (bool, np.bool_)) or not isinstance(l_max, (int, np.integer)) or l_max < 0: raise ValueError("l_max must be a nonneg integer.")
    
    l_max = int(l_max)
    basis = sph_harm_y_all(l_max, l_max, theta, phi)
    coefficients = basis.conj() @ (solid_angle_deltas * density)
    return {(degree, order): complex(coefficients[degree, order]) for degree in range(l_max + 1) for order in range(-degree, degree + 1)}

def gaussian_fourier_shell_coefficients(
    centers: NDArray[np.floating | np.integer],
    sigma: float,
    k: float,
    l_max: int,
) -> dict[tuple[int, int], complex]:
    """Return complex Fourier-shell coefficients keyed by (degree, order).

    Centers are an (N, 3) array of Cartesian offsets from the metal in angstroms. 
    Each center defines a unit-integral Gaussian with standard deviation sigma in angstroms. 
    The shell radius k is an angular wavenumber in radians per angstrom. 
    l_max is the highest harmonic degree to include.
    """
    if isinstance(l_max, (bool, np.bool_)) or not isinstance(l_max, (int, np.integer)) or l_max < 0: raise ValueError("l_max must be a nonneg integer.")
    l_max = int(l_max)
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all(): raise ValueError("centers must be finite Cartesian offsets of shape (N, 3).")
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(k) or k < 0: raise ValueError("sigma must be positive and k nonnegative, both finite.")

    x, y, z = centers.T
    radii = np.linalg.norm(centers, axis=1) # r = sqrt(x**2 + y**2 + z**2)
    theta = np.arctan2(np.hypot(x, y), z) # theta = atan2(sqrt(x**2 + y**2), z)
    phi = np.mod(np.arctan2(y, x), 2 * np.pi) # phi = atan2(y, x) mod 2*pi
    basis = sph_harm_y_all(l_max, l_max, theta, phi).conj() # basis = conjugate(Y_lm(theta, phi))
    gaussian_factor = 4 * np.pi * np.exp(-0.5 * (sigma * k) ** 2) 
    # Fourier factor for unit-integral Gaussians: 4*pi*exp(-(sigma*k)**2/2)
    coefficients = {}
    for degree in range(l_max + 1):
        radial = spherical_jn(degree, k * radii) # radial = j_l(k*r) spherical Bessel factor for center j
        # F_hat_lm(k) = 4*pi*exp(-(sigma*k)**2/2) * (-i)**l * sum_j j_l(k*r) * conjugate(Y_lm(theta, phi)).
        block = gaussian_factor * (-1j) ** degree * (basis[degree] @ radial)
        for order in range(-degree, degree + 1):
            coefficients[degree, order] = complex(block[order])
    return coefficients