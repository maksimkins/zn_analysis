from collections.abc import Iterable, Mapping
from typing import Any

import gemmi
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from .cryo_em import cryo_em_map_geometry
from .neighborhood import AtomKey


def sample_density_at_atoms(grid: gemmi.FloatGrid | gemmi.Ccp4Map,
    atom_details: Mapping[AtomKey, gemmi.Atom],
    atom_keys: Iterable[AtomKey] | None = None,
) -> dict[AtomKey, float]:
    selected_keys = atom_details.keys() if atom_keys is None else atom_keys
    return {
        atom_key: sample_density_at_position(grid, atom_details[atom_key].pos)
        for atom_key in selected_keys
    }


def sample_density_at_position(grid: gemmi.FloatGrid | gemmi.Ccp4Map,
    position: gemmi.Position,
) -> float:
    if isinstance(grid, gemmi.FloatGrid): return float(grid.interpolate_value(position))

    origin, spacing = cryo_em_map_geometry(grid)
    values = grid.grid.array
    coordinates = tuple(
        (value - start) / step
        for value, start, step in zip(
            (position.x, position.y, position.z), origin, spacing
        )
    )
    if any(
        index < 0 or index > size - 1
        for index, size in zip(coordinates, values.shape)
    ):
        return float("nan")
    return float(
        ndimage.map_coordinates(
            values,
            np.array(coordinates)[:, None],
            order=1,
            mode="constant",
            cval=np.nan,
        )[0]
    )


def sample_fields_at_atoms_nearest(
    fields: Mapping[str, npt.NDArray[np.floating[Any]]],
    reference_grid: gemmi.FloatGrid,
    atom_details: Mapping[AtomKey, gemmi.Atom],
    atom_keys: Iterable[AtomKey] | None = None,
) -> dict[str, dict[AtomKey, float]]:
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
    samples: dict[str, dict[AtomKey, float]] = {name: {} for name in fields}
    for atom_key in selected_keys:
        point = reference_grid.get_nearest_point(
            atom_details[atom_key].pos
        )
        for field_name, field in fields.items():
            samples[field_name][atom_key] = float(
                field[point.u, point.v, point.w]
            )
    return samples
