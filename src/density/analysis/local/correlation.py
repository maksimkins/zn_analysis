from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage


def calculate_voxel_sigmas( resolution: float, 
    grid_spacing: Iterable[float], 
    sigma_multiplier: float = 1.5) -> tuple[float, float, float]:
    
    spacing_u, spacing_v, spacing_w = grid_spacing
    sigma_angstroms = sigma_multiplier * resolution
    
    return ( sigma_angstroms / spacing_u, sigma_angstroms / spacing_v, sigma_angstroms / spacing_w )


def compute_fisher_z_field( rho1: npt.NDArray[np.floating[Any]], rho2: npt.NDArray[np.floating[Any]],
    sigmas_voxels: tuple[float, float, float],
    boundary: str = "periodic") -> tuple[npt.NDArray[np.float32], dict[str, npt.NDArray[np.float32]]]:

    if rho1.shape != rho2.shape or rho1.ndim != 3:
        raise ValueError("Density arrays must have the same three-dimensional shape")
    if boundary not in ("periodic", "nonperiodic"):
        raise ValueError("boundary must be 'periodic' or 'nonperiodic'")
    
    rho1_64 = rho1.astype(np.float64)
    rho2_64 = rho2.astype(np.float64)

    pad_mode = "wrap" if boundary == "periodic" else "constant"
    coverage = (np.ones(rho1.shape, dtype=np.float64) if boundary == "periodic"
        else ndimage.gaussian_filter(np.ones(rho1.shape, dtype=np.float64), sigma=sigmas_voxels, mode="constant", truncate=1.0)
    )

    M_rho1 = ndimage.gaussian_filter(rho1_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0) / coverage
    M_rho2 = ndimage.gaussian_filter(rho2_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0) / coverage

    M_rho1_rho2 = ndimage.gaussian_filter(rho1_64 * rho2_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0) / coverage
    M_rho1_sq = ndimage.gaussian_filter(rho1_64**2, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0) / coverage
    M_rho2_sq = ndimage.gaussian_filter(rho2_64**2, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0) / coverage

    numerator = M_rho1_rho2 - (M_rho1 * M_rho2)

    var_rho1 = np.clip(M_rho1_sq - (M_rho1**2), 0, None)
    var_rho2 = np.clip(M_rho2_sq - (M_rho2**2), 0, None)

    denominator = np.sqrt(var_rho1 * var_rho2)

    epsilon = 1e-10
    raw_correlation = numerator / (denominator + epsilon)
    raw_correlation = np.clip(raw_correlation, -0.9999, 0.9999)
    if boundary == "nonperiodic":
        raw_correlation[denominator <= epsilon] = np.nan

    fisher_z_field = np.arctanh(raw_correlation)

    diagnostic_fields = {
        "simulated_local_mean": M_rho1.astype(np.float32),
        "experimental_local_mean": M_rho2.astype(np.float32),
        "simulated_local_variance": var_rho1.astype(np.float32),
        "experimental_local_variance": var_rho2.astype(np.float32),
        "local_covariance": numerator.astype(np.float32),
        "pearson_denominator": denominator.astype(np.float32),
    }

    if boundary == "nonperiodic":
        diagnostic_fields["coverage"] = coverage.astype(np.float32)

    return fisher_z_field.astype(np.float32), diagnostic_fields
