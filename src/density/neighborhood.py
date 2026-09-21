from __future__ import annotations

from typing import TypedDict

import gemmi


AtomKey = tuple[str, str, int, str, str]
EnvironmentKey = tuple[str, str, int, str, str, str]
EnvironmentDistances = dict[EnvironmentKey, float]


class AtomDetails(TypedDict):
    element: str
    occupancy: float
    position: gemmi.Position


AtomDetailsByKey = dict[AtomKey, AtomDetails]
NeighborhoodResult = tuple[
    EnvironmentDistances,
    EnvironmentKey,
    AtomDetailsByKey,
]


def find_environment(
    structure: gemmi.Structure,
    target: AtomKey,
    radius: float,
    model_index: int = 0,
) -> NeighborhoodResult:
    model = structure[model_index]
    target_position: gemmi.Position | None = None
    atom_details: AtomDetailsByKey = {}

    for cra in model.all():
        atom_key: AtomKey = (
            cra.chain.name,
            cra.residue.name,
            cra.residue.seqid.num,
            cra.residue.seqid.icode,
            cra.atom.name,
        )
        atom_details[atom_key] = {
            "element": cra.atom.element.name,
            "occupancy": cra.atom.occ,
            "position": cra.atom.pos,
        }
        if atom_key == target:
            target_position = cra.atom.pos

    if target_position is None:
        raise ValueError(f"Target atom not found: {target}")

    search = gemmi.NeighborSearch(model, structure.cell, radius)
    search.populate(include_h=False)
    nearby_marks = search.find_atoms(target_position, "\0", radius=radius)

    environment: EnvironmentDistances = {}
    for mark in nearby_marks:
        cra = mark.to_cra(model)
        atom_key = (
            cra.chain.name,
            cra.residue.name,
            cra.residue.seqid.num,
            cra.residue.seqid.icode,
            cra.atom.name,
        )
        nearest_image = structure.cell.find_nearest_pbc_image(
            target_position,
            cra.atom.pos,
            mark.image_idx,
        )
        distance = nearest_image.dist()
        if distance > radius + 1e-3:
            raise ValueError(
                f"Neighbor-search distance {distance:.3f} A exceeds "
                f"the {radius:.1f} A radius for {atom_key}"
            )

        environment_key: EnvironmentKey = atom_key + (
            nearest_image.symmetry_code(),
        )
        if (
            environment_key not in environment
            or distance < environment[environment_key]
        ):
            environment[environment_key] = distance

    target_environment_key: EnvironmentKey = target + ("1_555",)
    environment[target_environment_key] = 0.0
    return environment, target_environment_key, atom_details
