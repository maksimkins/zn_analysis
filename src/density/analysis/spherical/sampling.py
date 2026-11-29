from itertools import product
from typing import Literal

import gemmi
import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_legendre

from s2fft.sampling import s2_samples

from ..sampling import sample_density_at_position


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
    """Sample a full periodic cell on S2FFTgrid in radius, theta, phi order."""
    if not isinstance(grid, gemmi.FloatGrid): raise TypeError("Shell sampling requires a full-cell Gemmi FloatGrid.")
    if min(grid.nu, grid.nv, grid.nw) < 1 or not np.isfinite(grid.unit_cell.volume) or grid.unit_cell.volume <= 0: raise ValueError("Expected a nonempty grid with a valid unit cell.")
    if not np.isfinite([center.x, center.y, center.z]).all(): raise ValueError("center must have finite Cartesian coordinates.")
    if radii.ndim != 1 or not radii.size or not np.isfinite(radii).all() or np.any(radii < 0): raise ValueError("radii must be a nonempty one-dimensional array of finite nonnegative values.")
    if isinstance(l_max, (bool, np.bool_)) or not isinstance(l_max, (int, np.integer)) or l_max < 0: raise ValueError("l_max must be a nonnegative integer.")

    
    bandlimit = int(l_max) + 1
    theta = s2_samples.thetas(bandlimit, sampling="gl") # gauss–legendre 
    phi = s2_samples.phis_equiang(bandlimit, sampling="gl") # gauss–legendre 
    sin_theta = np.sin(theta)[:, None]
    directions = np.stack((
        sin_theta * np.cos(phi),
        sin_theta * np.sin(phi),
        np.broadcast_to(np.cos(theta)[:, None], (theta.size, phi.size))
    ), axis=-1)

    samples = np.empty((radii.size, theta.size, phi.size), dtype=np.float64)
    for index, radius in enumerate(radii):
        for t, p in np.ndindex(theta.size, phi.size):
            x, y, z = radius * directions[t, p]
            position = gemmi.Position(center.x + x, center.y + y, center.z + z)
            samples[index, t, p] = sample_density_at_position(grid, position, order=order)

    return samples


