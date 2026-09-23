from collections.abc import Iterable, Mapping
import math
from typing import Any

import gemmi
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from .neighborhood import AtomDetails, AtomKey


DensityArray = npt.NDArray[np.floating[Any]]
Float32Array = npt.NDArray[np.float32]
DensitySamples = dict[AtomKey, float]
LocalMomentSamples = dict[str, DensitySamples]

# done the regid spherical calculations,
# might be change to compute stats using Gaussian kernel instead

def _create_spherical_kernel(
    grid: gemmi.FloatGrid,
    radius: float,
) -> npt.NDArray[np.float64]:
    if radius <= 0:
        raise ValueError("Sphere radius must be positive")

    reciprocal_cell = grid.unit_cell.reciprocal()
    extents = (
        math.ceil(radius * reciprocal_cell.a * grid.nu),
        math.ceil(radius * reciprocal_cell.b * grid.nv),
        math.ceil(radius * reciprocal_cell.c * grid.nw),
    )
    kernel = np.zeros(
        tuple((2 * extent) + 1 for extent in extents),
        dtype=np.float64,
    )

    for kernel_u, offset_u in enumerate(range(-extents[0], extents[0] + 1)):
        for kernel_v, offset_v in enumerate(
            range(-extents[1], extents[1] + 1)
        ):
            for kernel_w, offset_w in enumerate(
                range(-extents[2], extents[2] + 1)
            ):
                position = grid.unit_cell.orthogonalize(
                    gemmi.Fractional(
                        offset_u / grid.nu,
                        offset_v / grid.nv,
                        offset_w / grid.nw,
                    )
                )
                distance = math.sqrt(
                    position.x**2 + position.y**2 + position.z**2
                )
                if distance <= radius + 1e-9:
                    kernel[kernel_u, kernel_v, kernel_w] = 1.0

    point_count = float(np.sum(kernel))
    if point_count == 0:
        raise ValueError("Sphere contains no map grid points")
    kernel /= point_count
    return kernel


def compute_local_spherical_moments(
    grid: gemmi.FloatGrid,
    radius: float,
) -> tuple[Float32Array, Float32Array]:
    density = np.array(grid, copy=False).astype(np.float64)
    if not np.all(np.isfinite(density)):
        raise ValueError("Difference map contains non-finite values")

    kernel = _create_spherical_kernel(grid, radius)
    local_mean = ndimage.convolve(density, kernel, mode="wrap")
    local_mean_square = ndimage.convolve(
        density**2,
        kernel,
        mode="wrap",
    )
    local_variance = np.clip(
        local_mean_square - local_mean**2,
        0.0,
        None,
    )
    return (
        local_mean.astype(np.float32),
        local_variance.astype(np.float32),
    )


def calculate_map_mean_std(grid: gemmi.FloatGrid) -> tuple[float, float]:
    density = np.array(grid, copy=False).astype(np.float64)
    if not np.all(np.isfinite(density)):
        raise ValueError("Difference map contains non-finite values")
    return float(np.mean(density)), float(np.std(density))


def normalize_local_moments(
    local_mean: DensityArray,
    local_variance: DensityArray,
    map_mean: float,
    map_std: float,
) -> tuple[Float32Array, Float32Array]:
    if not math.isfinite(map_std) or map_std <= 0:
        invalid_mean = np.full(local_mean.shape, np.nan, dtype=np.float32)
        invalid_variance = np.full(
            local_variance.shape,
            np.nan,
            dtype=np.float32,
        )
        return invalid_mean, invalid_variance

    normalized_mean = (local_mean - map_mean) / map_std
    normalized_variance = local_variance / (map_std**2)
    return (
        normalized_mean.astype(np.float32),
        normalized_variance.astype(np.float32),
    )


def sample_fields_at_atoms_nearest(
    fields: Mapping[str, DensityArray],
    reference_grid: gemmi.FloatGrid,
    atom_details: Mapping[AtomKey, AtomDetails],
    atom_keys: Iterable[AtomKey] | None = None,
) -> LocalMomentSamples:
    expected_shape = (
        reference_grid.nu,
        reference_grid.nv,
        reference_grid.nw,
    )
    for field_name, field in fields.items():
        if field.shape != expected_shape:
            raise ValueError(
                f"{field_name} shape {field.shape} does not match "
                f"map shape {expected_shape}"
            )

    selected_keys = atom_details.keys() if atom_keys is None else atom_keys
    samples: LocalMomentSamples = {name: {} for name in fields}
    for atom_key in selected_keys:
        point = reference_grid.get_nearest_point(
            atom_details[atom_key]["position"]
        )
        for field_name, field in fields.items():
            samples[field_name][atom_key] = float(
                field[point.u, point.v, point.w]
            )
    return samples
