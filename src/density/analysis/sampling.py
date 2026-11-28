from collections.abc import Iterable, Mapping
from typing import Any, Literal

import gemmi
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from ..maps.cryo_em import cryo_em_map_geometry
from .neighborhood import AtomKey


def sample_density_at_atoms(grid: gemmi.FloatGrid | gemmi.Ccp4Map, atom_details: Mapping[AtomKey, gemmi.Atom],
    atom_keys: Iterable[AtomKey] | None = None,
) -> dict[AtomKey, float]:
    selected_keys = atom_details.keys() if atom_keys is None else atom_keys
    return { atom_key: sample_density_at_position(grid, atom_details[atom_key].pos) for atom_key in selected_keys}


def sample_density_at_position(
    grid: gemmi.FloatGrid | gemmi.Ccp4Map,
    position: gemmi.Position,
    *,
    order: Literal[1, 3] = 1,
) -> float:
    """Interpolate at a Cartesian position using linear (1) or cubic (3) sampling.

    Full-cell FloatGrid maps are periodic.
    Positions outside a cropped
    -- cryo-EM map return NaN.
    """
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order not in (1, 3): raise ValueError("Interpolation order must be 1 (linear) or 3 (cubic).")

    if isinstance(grid, gemmi.FloatGrid): return float(grid.interpolate_value(position, int(order)))

    origin, spacing = cryo_em_map_geometry(grid)
    values = grid.grid.array
    coordinates = tuple((value - start) / step for value, start, step in zip((position.x, position.y, position.z), origin, spacing))

    if any(index < 0 or index > size - 1 for index, size in zip(coordinates, values.shape)): return float("nan")
    
    return float(ndimage.map_coordinates(values, np.array(coordinates)[:, None], order=int(order), mode="constant", cval=np.nan)[0])


def sample_fields_at_atoms_nearest(
    fields: Mapping[str, npt.NDArray[np.floating[Any]]],
    reference_grid: gemmi.FloatGrid,
    atom_details: Mapping[AtomKey, gemmi.Atom],
    atom_keys: Iterable[AtomKey] | None = None,
) -> dict[str, dict[AtomKey, float]]:
    
    expected_shape = ( reference_grid.nu, reference_grid.nv, reference_grid.nw)
    for field_name, field in fields.items():
        if field.shape != expected_shape: raise ValueError(f"{field_name} shape {field.shape} does not match \nmap shape {expected_shape}")

    selected_keys = atom_details.keys() if atom_keys is None else atom_keys
    samples: dict[str, dict[AtomKey, float]] = {name: {} for name in fields}
    for atom_key in selected_keys:
        point = reference_grid.get_nearest_point(atom_details[atom_key].pos)

        for field_name, field in fields.items():
            samples[field_name][atom_key] = float(field[point.u, point.v, point.w])
            
    return samples
