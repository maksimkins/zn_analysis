from collections.abc import Mapping

import gemmi
import numpy as np

from ..analysis.neighborhood import AtomKey, EnvironmentKey
from ..analysis.sampling import sample_density_at_position, sample_fields_at_atoms_nearest
from ..analysis.local.xray_difference import calculate_map_mean_std, compute_local_spherical_moments, normalize_local_moments


def calculate_anomalous_atom_statistics(grid: gemmi.FloatGrid, environment: Mapping[EnvironmentKey, float],
    atom_details: Mapping[AtomKey, gemmi.Atom], moment_radius: float, peak_radius: float) -> dict[EnvironmentKey, dict[str, float]]:
    map_mean, map_std = calculate_map_mean_std(grid)
    if not np.isfinite(map_std) or map_std <= 0:
        raise ValueError("Invalid anomalous map standard deviation")
    local_mean, local_variance = compute_local_spherical_moments(grid, moment_radius)
    mean_sigma, variance_sigma2 = normalize_local_moments(local_mean, local_variance, map_mean, map_std)
    atom_keys = {key[:5] for key in environment}
    fields = sample_fields_at_atoms_nearest(
        {
            "local_mean_raw": local_mean,
            "local_variance_raw": local_variance,
            "local_mean_sigma": mean_sigma,
            "local_variance_sigma2": variance_sigma2,
        }, grid, atom_details, atom_keys)

    statistics: dict[EnvironmentKey, dict[str, float]] = {}
    for key, _ in sorted(environment.items(), key=lambda item: item[1]):
        atom_key = key[:5]
        atom = atom_details[atom_key]
        position = atom.pos
        radius = peak_radius
        atom_value = sample_density_at_position(grid, atom.pos)

        values = np.array(grid, copy=False)
        cell = grid.unit_cell
        fractional = cell.fractionalize(position)
        center = (round(fractional.x * grid.nu), round(fractional.y * grid.nv), round(fractional.z * grid.nw))
        reciprocal = cell.reciprocal()
        extents = (int(np.ceil(radius * reciprocal.a * grid.nu)) + 1, 
                   int(np.ceil(radius * reciprocal.b * grid.nv)) + 1, 
                   int(np.ceil(radius * reciprocal.c * grid.nw)) + 1)
        highest = (float("-inf"), float("nan"))
        lowest = (float("inf"), float("nan"))
        for du in range(-extents[0], extents[0] + 1):
            for dv in range(-extents[1], extents[1] + 1):
                for dw in range(-extents[2], extents[2] + 1):
                    u = (center[0] + du) % grid.nu
                    v = (center[1] + dv) % grid.nv
                    w = (center[2] + dw) % grid.nw
                    voxel = cell.orthogonalize(gemmi.Fractional(u / grid.nu, v / grid.nv, w / grid.nw))
                    distance = cell.find_nearest_pbc_image(position, voxel, 0).dist()
                    if distance > radius:
                        continue
                    value = float(values[u, v, w])
                    if value > highest[0]:
                        highest = (value, distance)
                    if value < lowest[0]:
                        lowest = (value, distance)
        if not np.isfinite(highest[0]):
            peak, peak_distance, trough, trough_distance = (float("nan"),) * 4
        else:
            peak, peak_distance, trough, trough_distance = highest[0], highest[1], lowest[0], lowest[1]

        statistics[key] = {
            "map_mean": map_mean,
            "map_std": map_std,
            "atom_value_raw": atom_value,
            "atom_value_sigma": (atom_value - map_mean) / map_std,
            "positive_peak_raw": peak,
            "positive_peak_sigma": (peak - map_mean) / map_std,
            "positive_peak_distance_angstrom": peak_distance,
            "negative_peak_raw": trough,
            "negative_peak_sigma": (trough - map_mean) / map_std,
            "negative_peak_distance_angstrom": trough_distance,
            "local_mean_raw": fields["local_mean_raw"][atom_key],
            "local_variance_raw": fields["local_variance_raw"][atom_key],
            "local_mean_sigma": fields["local_mean_sigma"][atom_key],
            "local_variance_sigma2": fields["local_variance_sigma2"][atom_key],
            "moment_radius_angstrom": moment_radius,
            "peak_radius_angstrom": peak_radius,
        }
    return statistics
