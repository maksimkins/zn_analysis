from typing import Literal

import gemmi
import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_legendre

from s2fft.sampling import s2_samples


def gl_radial_quadrature(r: float, n_shells: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Gauss–Legendre radii in angstroms and weights for dr on [0, r]."""
    if not np.isfinite(r) or r <= 0: raise ValueError("radius must be finite and positive.")
    if isinstance(n_shells, (bool, np.bool_)) or not isinstance(n_shells, (int, np.integer)) or n_shells < 1: raise ValueError("n_shells must be a positive integer.")

    nodes, weights = roots_legendre(int(n_shells))
    half_radius = r / 2

    return half_radius * (nodes + 1), half_radius * weights


def sample_density_on_shells(
    grid: gemmi.FloatGrid,
    center: gemmi.Position,
    radii: NDArray[np.float64],
    l_max: int,
    order: Literal[1, 3] = 1
) -> NDArray[np.float64]:
    """Return real density samples on concentric Gauss-Legendre shells.

    The center is a Cartesian position and the radii r_q are in angstroms.
    The angular grid uses S2FFT bandlimit L = l_max + 1. 
    The interpolation order is 1 for linear or 3 for cubic sampling on the periodic cell.

    The float64 output has shape (n_shells, L, 2 * L - 1). Entry [q, t, p]
    is the density at center + r_q * direction(theta_t, phi_p).

    Interpolating one array of positions per shell replaces calls for individual points and bounds the coordinate buffer to one shell.
    """
    if not isinstance(grid, gemmi.FloatGrid): raise TypeError("Shell sampling requires a full-cell Gemmi FloatGrid.")
    if min(grid.nu, grid.nv, grid.nw) < 1 or not np.isfinite(grid.unit_cell.volume) or grid.unit_cell.volume <= 0: raise ValueError("Expected a nonempty grid with a valid unit cell.")
    if not np.isfinite([center.x, center.y, center.z]).all(): raise ValueError("center must have finite Cartesian coordinates.")
    if radii.ndim != 1 or not radii.size or not np.isfinite(radii).all() or np.any(radii < 0): raise ValueError("radii must be a nonempty one-dimensional array of finite nonnegative values.")
    if isinstance(l_max, (bool, np.bool_)) or not isinstance(l_max, (int, np.integer)) or l_max < 0: raise ValueError("l_max must be a nonnegative integer.")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order not in (1, 3): raise ValueError("Interpolation order must be 1 (linear) or 3 (cubic).")

    bandlimit = int(l_max) + 1
    theta = s2_samples.thetas(bandlimit, sampling="gl") # gauss–legendre 
    phi = s2_samples.phis_equiang(bandlimit, sampling="gl") # gauss–legendre 
    sin_theta = np.sin(theta)[:, None]
    directions = np.stack((
        sin_theta * np.cos(phi),
        sin_theta * np.sin(phi),
        np.broadcast_to(np.cos(theta)[:, None], (theta.size, phi.size))
    ), axis=-1)

    center_xyz = np.array([center.x, center.y, center.z])
    directions = directions.reshape(-1, 3)
    samples = np.empty((radii.size, theta.size, phi.size), dtype=np.float64)
    for index, radius in enumerate(radii):
        positions = center_xyz + radius * directions
        values = grid.interpolate_position_array(positions, order=int(order))
        samples[index] = values.reshape(theta.size, phi.size)

    return samples


