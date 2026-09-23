from collections.abc import Iterable
import math
from typing import Sequence, TypedDict, Union, cast

import gemmi
import numpy as np

from .neighborhood import AtomKey


AtomScoreValue = Union[str, int, float]
AtomScoreRow = dict[str, AtomScoreValue]
AtomScoreLookup = dict[AtomKey, AtomScoreRow]
ZetaReferenceResult = tuple[float, float, float, float]
ZetaScoreResult = tuple[float, float, list[AtomScoreRow], float, float]


class BaselineCandidate(TypedDict):
    fisher_z: float
    b_iso: float


class LocalBStatistics(TypedDict):
    count: int
    coverage: float
    median: float
    difference: float
    ratio: float
    mad: float
    robust_z: float


def index_atom_scores(results: Iterable[AtomScoreRow]) -> AtomScoreLookup:
    """Index score rows by chain, residue, sequence ID, insertion code, atom."""
    return {
        cast(
            AtomKey,
            (
                result["chain"],
                result["residue"],
                result["seqid_num"],
                result["seqid_icode"],
                result["atom"],
            ),
        ): result
        for result in results
    }


def calculate_zeta_reference(
    baseline_candidates: Sequence[BaselineCandidate],
    iqr_multiplier: float = 1.5,
) -> ZetaReferenceResult:
    b_factors = np.array(
        [candidate["b_iso"] for candidate in baseline_candidates]
    )
    q1 = np.percentile(b_factors, 25)
    q3 = np.percentile(b_factors, 75)
    iqr = q3 - q1

    lower_bound = q1 - (iqr_multiplier * iqr)
    upper_bound = q3 + (iqr_multiplier * iqr)

    filtered_fisher_z = [
        candidate["fisher_z"]
        for candidate in baseline_candidates
        if lower_bound <= candidate["b_iso"] <= upper_bound
    ]

    global_array = np.array(filtered_fisher_z)
    z_mean_global = np.mean(global_array)
    z_std_global = np.std(global_array, ddof=1)
    return z_mean_global, z_std_global, lower_bound, upper_bound


def calculate_local_b_statistics(
    target_b_factor: float,
    environment_b_factors: Sequence[float],
) -> LocalBStatistics:
    valid_values = np.array(
        [value for value in environment_b_factors if math.isfinite(value)],
        dtype=float,
    )
    total_count = len(environment_b_factors)
    count = len(valid_values)
    coverage = count / total_count if total_count else math.nan
    median = float(np.median(valid_values)) if count else math.nan
    mad = (
        float(np.median(np.abs(valid_values - median)))
        if count
        else math.nan
    )
    difference = (
        float(target_b_factor - median)
        if math.isfinite(median)
        else math.nan
    )
    ratio = (
        float(target_b_factor / median)
        if math.isfinite(median) and median != 0
        else math.nan
    )
    robust_z = (
        float(difference / (1.4826 * mad))
        if count >= 3 and math.isfinite(mad) and mad > 0
        else math.nan
    )

    return {
        "count": count,
        "coverage": coverage,
        "median": median,
        "difference": difference,
        "ratio": ratio,
        "mad": mad,
        "robust_z": robust_z,
    }


def calculate_all_zeta_scores(
    structure: gemmi.Structure,
    corr_grid: gemmi.FloatGrid,
    iqr_multiplier: float = 1.5,
) -> ZetaScoreResult:
    baseline_candidates: list[BaselineCandidate] = []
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

    z_mean_global, z_std_global, lower_bound, upper_bound = (
        calculate_zeta_reference(baseline_candidates, iqr_multiplier)
    )

    for result in all_results:
        result["zeta_score"] = (
            result["fisher_z_val"] - z_mean_global
        ) / z_std_global

    return z_mean_global, z_std_global, all_results, lower_bound, upper_bound
