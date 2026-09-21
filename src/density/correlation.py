from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import gemmi
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from .neighborhood import AtomDetails, AtomKey


DensityArray = npt.NDArray[np.floating[Any]]
Float32Array = npt.NDArray[np.float32]
CorrelationDiagnostics = dict[str, Float32Array]
DensitySamples = dict[AtomKey, float]
VoxelSigmas = tuple[float, float, float]


def calculate_voxel_sigmas(
    resolution: float,
    grid_spacing: Iterable[float],
    sigma_multiplier: float = 1.5,
) -> VoxelSigmas:
    spacing_u, spacing_v, spacing_w = grid_spacing
    sigma_angstroms = sigma_multiplier * resolution
    return (
        sigma_angstroms / spacing_u,
        sigma_angstroms / spacing_v,
        sigma_angstroms / spacing_w,
    )


def sample_density_at_atoms(
    grid: gemmi.FloatGrid,
    atom_details: Mapping[AtomKey, AtomDetails],
    atom_keys: Iterable[AtomKey] | None = None,
) -> DensitySamples:
    selected_keys = atom_details.keys() if atom_keys is None else atom_keys
    return {
        atom_key: float(
            grid.interpolate_value(atom_details[atom_key]["position"])
        )
        for atom_key in selected_keys
    }


def compute_fisher_z_field(
    rho1: DensityArray,
    rho2: DensityArray,
    sigmas_voxels: tuple[float, float, float],
) -> tuple[Float32Array, CorrelationDiagnostics]:
    rho1_64 = rho1.astype(np.float64)
    rho2_64 = rho2.astype(np.float64)

    pad_mode = "wrap"

    M_rho1 = ndimage.gaussian_filter(rho1_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0)
    M_rho2 = ndimage.gaussian_filter(rho2_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0)

    M_rho1_rho2 = ndimage.gaussian_filter(rho1_64 * rho2_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0)
    M_rho1_sq = ndimage.gaussian_filter(rho1_64**2, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0)
    M_rho2_sq = ndimage.gaussian_filter(rho2_64**2, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0)

    numerator = M_rho1_rho2 - (M_rho1 * M_rho2)
    var_rho1 = np.clip(M_rho1_sq - (M_rho1**2), 0, None)
    var_rho2 = np.clip(M_rho2_sq - (M_rho2**2), 0, None)

    denominator = np.sqrt(var_rho1 * var_rho2)

    epsilon = 1e-10
    raw_correlation = numerator / (denominator + epsilon)
    raw_correlation = np.clip(raw_correlation, -0.9999, 0.9999)

    fisher_z_field = np.arctanh(raw_correlation)

    diagnostic_fields: CorrelationDiagnostics = {
        "simulated_local_mean": M_rho1.astype(np.float32),
        "experimental_local_mean": M_rho2.astype(np.float32),
        "simulated_local_variance": var_rho1.astype(np.float32),
        "experimental_local_variance": var_rho2.astype(np.float32),
        "local_covariance": numerator.astype(np.float32),
        "pearson_denominator": denominator.astype(np.float32),
    }

    return fisher_z_field.astype(np.float32), diagnostic_fields
