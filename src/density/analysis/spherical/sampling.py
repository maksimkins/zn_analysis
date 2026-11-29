from itertools import product
from typing import Literal

import gemmi
import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_legendre

from ..sampling import sample_density_at_position



def sample_voxels_in_ball(grid: gemmi.FloatGrid, center: gemmi.Position, 
    radius: float, boundary_subdivisions: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return Cartesian offsets (angstroms), grid densities, and volumes (angstroms cubed).

    The grid must cover a complete periodic unit cell. 
    Each value represents its centered voxel. 
    At the boundary, split that voxel into equal subcells and return the in-ball midpoints with the original voxel's density.
    """
    if not isinstance(grid, gemmi.FloatGrid): raise TypeError("Direct voxel sampling requires a full-cell Gemmi FloatGrid.")
    if not np.isfinite(radius) or radius <= 0: raise ValueError("Ball radius must be finite and positive.")
    if (isinstance(boundary_subdivisions, (bool, np.bool_)) or not isinstance(boundary_subdivisions, (int, np.integer)) or boundary_subdivisions < 1): raise ValueError("boundary_subdivisions must be a positive integer.")

    #unit_cell to the actual distances between cells
    values = grid.array
    shape = np.array(values.shape)
    axes = np.asarray(grid.unit_cell.orth.mat) / shape
    voxel_volume = grid.unit_cell.volume / int(np.prod(shape))
    center_xyz = np.array([center.x, center.y, center.z])
    
    if not np.isfinite(center_xyz).all() or not np.isfinite(voxel_volume) or voxel_volume <= 0: raise ValueError("Expected a finite center and a valid unit cell.")

    # grid to indices and offsets
    inverse = np.linalg.inv(axes)
    center_index = inverse @ center_xyz
    extent = radius * np.linalg.norm(inverse, axis=1) + 0.5
    lower = np.ceil(center_index - extent).astype(int)
    upper = np.floor(center_index + extent).astype(int)
    indices = np.stack(np.meshgrid(
        *(np.arange(lo, hi + 1) for lo, hi in zip(lower, upper)), indexing="ij",
    ), axis=-1).reshape(-1, 3)
    offsets = (indices - center_index) @ axes.T

    # getting the distances froom the center and boundary
    corners = np.array(list(product((-0.5, 0.5), repeat=3))) @ axes.T
    reach = np.linalg.norm(corners, axis=1).max()
    distances = np.linalg.norm(offsets, axis=1)
    interior = distances + reach <= radius
    boundary = ~interior & (distances < radius + reach)

    # getting indices of the voxels
    density = values[tuple((indices % shape).T)].astype(np.float64)
    points = [offsets[interior]]
    samples = [density[interior]]
    volumes = [np.full(interior.sum(), voxel_volume)]

    steps = (np.arange(boundary_subdivisions) + 0.5) / boundary_subdivisions - 0.5
    subcell_offsets = np.array(list(product(steps, repeat=3))) @ axes.T
    subcell_volume = voxel_volume / boundary_subdivisions**3
    for offset, value in zip(offsets[boundary], density[boundary]):
        candidates = offset + subcell_offsets
        inside = candidates[np.einsum("ij,ij->i", candidates, candidates) <= radius**2]
        if len(inside):
            points.append(inside)
            samples.append(np.full(len(inside), value))
            volumes.append(np.full(len(inside), subcell_volume))

    return np.concatenate(points), np.concatenate(samples), np.concatenate(volumes)
