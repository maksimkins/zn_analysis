import math
from typing import Any

import gemmi
import numpy as np
import numpy.typing as npt
from scipy import ndimage


def compute_local_spherical_moments(grid: gemmi.FloatGrid,
    radius: float,) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    
    density = np.array(grid, copy=False).astype(np.float64)
    if not np.all(np.isfinite(density)):
        raise ValueError("Difference map contains non-finite values")
    if radius <= 0:
            raise ValueError("Sphere radius must be positive")
    reciprocal_cell = grid.unit_cell.reciprocal()
    extents = (math.ceil(radius * reciprocal_cell.a * grid.nu), 
            math.ceil(radius * reciprocal_cell.b * grid.nv),
            math.ceil(radius * reciprocal_cell.c * grid.nw))
    
    kernel = np.zeros(tuple((2 * extent) + 1 for extent in extents), dtype=np.float64)
    
    for kernel_u, offset_u in enumerate(range(-extents[0], extents[0] + 1)):
        for kernel_v, offset_v in enumerate(range(-extents[1], extents[1] + 1)):
            for kernel_w, offset_w in enumerate(range(-extents[2], extents[2] + 1)):
                position = grid.unit_cell.orthogonalize(gemmi.Fractional(offset_u / grid.nu, offset_v / grid.nv, offset_w / grid.nw))
                distance = math.sqrt(position.x**2 + position.y**2 + position.z**2)
                if distance <= radius + 1e-9:
                    kernel[kernel_u, kernel_v, kernel_w] = 1.0
    
    point_count = float(np.sum(kernel))
    if point_count == 0:
        raise ValueError("Sphere contains no map grid points")
    kernel /= point_count

    local_mean = ndimage.convolve(density, kernel, mode="wrap")
    local_mean_square = ndimage.convolve( density**2, kernel, mode="wrap")
    local_variance = np.clip(local_mean_square - local_mean**2, 0.0, None)
    
    return (local_mean.astype(np.float32), local_variance.astype(np.float32) )


def calculate_map_mean_std(grid: gemmi.FloatGrid) -> tuple[float, float]:
    density = np.array(grid, copy=False).astype(np.float64)
    if not np.all(np.isfinite(density)):
        raise ValueError("Difference map contains non-finite values")
    return float(np.mean(density)), float(np.std(density))


def normalize_local_moments(
    local_mean: npt.NDArray[np.floating[Any]],
    local_variance: npt.NDArray[np.floating[Any]],
    map_mean: float,
    map_std: float,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    
    if not math.isfinite(map_std) or map_std <= 0:
        invalid_mean = np.full(local_mean.shape, np.nan, dtype=np.float32)
        invalid_variance = np.full( local_variance.shape, np.nan, dtype=np.float32)
        return invalid_mean, invalid_variance

    normalized_mean = (local_mean - map_mean) / map_std
    normalized_variance = local_variance / (map_std**2)
    return ( normalized_mean.astype(np.float32), normalized_variance.astype(np.float32) )


