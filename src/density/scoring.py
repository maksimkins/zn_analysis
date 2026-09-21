from __future__ import annotations

from typing import Union

import gemmi
import numpy as np


AtomScoreValue = Union[str, int, float]
AtomScoreRow = dict[str, AtomScoreValue]
ZetaScoreResult = tuple[float, float, list[AtomScoreRow], float, float]


def calculate_all_zeta_scores(
    structure: gemmi.Structure,
    corr_grid: gemmi.FloatGrid,
    iqr_multiplier: float = 1.5,
) -> ZetaScoreResult:
    baseline_candidates = []
    all_results = []

    for model in structure:
        for cra in model.all():
            res = cra.residue
            atom = cra.atom

            fisher_z = corr_grid.interpolate_value(atom.pos)

            info = gemmi.find_tabulated_residue(res.name)
            is_polymer = info.is_amino_acid() or info.is_nucleic_acid()

            is_hydrogen = atom.element.name == "H" or atom.element.name == "D"

            if is_polymer and not is_hydrogen:
                baseline_candidates.append({"fisher_z": fisher_z, "b_iso": atom.b_iso})

            all_results.append(
                {
                    "chain": cra.chain.name,
                    "residue": res.name,
                    "seqid_num": res.seqid.num,
                    "seqid_icode": res.seqid.icode,
                    "atom": atom.name,
                    "fisher_z_val": fisher_z,
                    "b_factor": atom.b_iso,
                    "occupancy": atom.occ,
                }
            )

    b_factors = np.array([c["b_iso"] for c in baseline_candidates])
    q1 = np.percentile(b_factors, 25)
    q3 = np.percentile(b_factors, 75)
    iqr = q3 - q1

    lower_bound = q1 - (iqr_multiplier * iqr)
    upper_bound = q3 + (iqr_multiplier * iqr)

    filtered_fisher_z = [
        c["fisher_z"]
        for c in baseline_candidates
        if lower_bound <= c["b_iso"] <= upper_bound
    ]

    global_array = np.array(filtered_fisher_z)
    z_mean_global = np.mean(global_array)
    z_std_global = np.std(global_array, ddof=1)

    for result in all_results:
        result["zeta_score"] = (
            result["fisher_z_val"] - z_mean_global
        ) / z_std_global

    return z_mean_global, z_std_global, all_results, lower_bound, upper_bound
