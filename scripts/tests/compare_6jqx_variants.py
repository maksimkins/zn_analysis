"""Compare original 6JQX Zn model with refined Ca and Mg models."""

import csv
import math
import os
import sys

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIRECTORY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
SOURCE_DIRECTORY = os.path.join(ROOT_DIRECTORY, "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from density.calculated import calculate_xray_density, calculate_xray_model_mask
from density.correlation import (
    calculate_voxel_sigmas,
    compute_fisher_z_field,
    sample_density_at_atoms,
)
from density.difference import (
    calculate_map_mean_std,
    compute_local_spherical_moments,
    normalize_local_moments,
    sample_fields_at_atoms_nearest,
)
from density.io import (
    create_grid_from_array,
    read_mtz_map,
    write_ccp4_map,
)
from density.neighborhood import find_environment
from density.scoring import (
    calculate_all_zeta_scores,
    calculate_local_b_statistics,
    index_atom_scores,
)


CASE_DIRECTORY = os.path.join(ROOT_DIRECTORY, "pdbs", "test", "6jqx")
RESULTS_DIRECTORY = os.path.join(
    ROOT_DIRECTORY, "scripts", "tests", "results", "comparison"
)

ENVIRONMENT_RADIUS = 4.0
IQR_MULTIPLIER = 1.5
DIFFERENCE_RADIUS_MULTIPLIER = 1.5
WRITE_DIAGNOSTIC_MAPS = False

CASES = {
    "original_zn": {
        "label": "Original Zn",
        "metal": "Zn",
        "structure_path": os.path.join(CASE_DIRECTORY, "6jqx.pdb"),
        "mtz_path": os.path.join(CASE_DIRECTORY, "6jqx_map.mtz"),
        "target": ("A", "ZN", 402, " ", "ZN"),
    },
    "refined_ca": {
        "label": "Refined Ca",
        "metal": "Ca",
        "structure_path": os.path.join(
            CASE_DIRECTORY, "variants", "Ca", "6jqx.pdb"
        ),
        "mtz_path": os.path.join(
            CASE_DIRECTORY, "variants", "Ca", "6jqx.mtz"
        ),
        "target": ("D", "CA", 1, " ", "CA"),
    },
    "refined_mg": {
        "label": "Refined Mg",
        "metal": "Mg",
        "structure_path": os.path.join(
            CASE_DIRECTORY, "variants", "Mg", "6jqx.pdb"
        ),
        "mtz_path": os.path.join(
            CASE_DIRECTORY, "variants", "Mg", "6jqx.mtz"
        ),
        "target": ("E", "MG", 1, " ", "MG"),
    },
}


def format_atom_identifier(row, include_details=False):
    insertion_code = str(row["seqid_icode"]).strip()
    label = (
        f"{row['chain']}:{row['residue']} "
        f"{row['seqid_num']}{insertion_code} {row['atom']}"
    )
    symmetry_code = str(row.get("symmetry_code", "")).strip()
    if symmetry_code and symmetry_code != "1_555":
        label += f" [{symmetry_code}]"
    if row.get("role") == "target":
        label = f"TARGET: {label}"
    if include_details:
        label += (
            f" | B={float(row['b_factor']):.2f} A^2, "
            f"occ={float(row['occupancy']):.2f}"
        )
    return label


def calculate_case(case_id, case):
    print(f"\n===== {case['label']} =====")
    for path in (case["structure_path"], case["mtz_path"]):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    structure = gemmi.read_structure(case["structure_path"])
    mtz, experimental_grid = read_mtz_map(case["mtz_path"])
    _, difference_grid = read_mtz_map(
        case["mtz_path"],
        amplitude_column="DELFWT",
        phase_column="PHDELWT",
    )
    resolution = mtz.resolution_high()

    simulated_grid = calculate_xray_density(
        structure[0], experimental_grid, resolution
    )

    experimental_array = np.array(experimental_grid, copy=False)
    simulated_array = np.array(simulated_grid, copy=False)
    sigmas_voxels = calculate_voxel_sigmas(
        resolution,
        experimental_grid.spacing,
    )

    fisher_z_field, diagnostic_fields = compute_fisher_z_field(
        simulated_array, experimental_array, sigmas_voxels
    )

    model_mask = calculate_xray_model_mask(structure, experimental_grid)
    fisher_z_field[model_mask < 0.5] = 0.0

    environment, target_environment_key, atom_details = find_environment(
        structure,
        case["target"],
        ENVIRONMENT_RADIUS,
    )
    local_atom_tuples = {key[:5] for key in environment}

    difference_radius = DIFFERENCE_RADIUS_MULTIPLIER * resolution
    difference_local_mean, difference_local_variance = (
        compute_local_spherical_moments(
            difference_grid,
            difference_radius,
        )
    )
    difference_map_mean, difference_map_std = calculate_map_mean_std(
        difference_grid
    )
    (
        difference_local_mean_normalized,
        difference_local_variance_normalized,
    ) = normalize_local_moments(
        difference_local_mean,
        difference_local_variance,
        difference_map_mean,
        difference_map_std,
    )
    difference_fields = {
        "difference_local_mean": difference_local_mean,
        "difference_local_variance": difference_local_variance,
        "difference_local_mean_normalized": (
            difference_local_mean_normalized
        ),
        "difference_local_variance_normalized": (
            difference_local_variance_normalized
        ),
    }
    difference_values = sample_fields_at_atoms_nearest(
        difference_fields,
        difference_grid,
        atom_details,
        local_atom_tuples,
    )

    if WRITE_DIAGNOSTIC_MAPS:
        maps_directory = os.path.join(RESULTS_DIRECTORY, "maps")
        os.makedirs(maps_directory, exist_ok=True)
        for field_name, field in difference_fields.items():
            field_grid = create_grid_from_array(field, difference_grid)
            write_ccp4_map(
                field_grid,
                os.path.join(
                    maps_directory,
                    f"{case_id}_{field_name}.ccp4",
                ),
            )

    diagnostic_values = {}
    for field_name, field in diagnostic_fields.items():
        field_grid = create_grid_from_array(field, experimental_grid)
        diagnostic_values[field_name] = sample_density_at_atoms(
            field_grid,
            atom_details,
            local_atom_tuples,
        )

    fisher_z_grid = create_grid_from_array(fisher_z_field, experimental_grid)
    global_mean, global_std, results, b_min, b_max = calculate_all_zeta_scores(
        structure, fisher_z_grid, iqr_multiplier=IQR_MULTIPLIER
    )
    results_lookup = index_atom_scores(results)

    atom_rows = []
    for environment_key, distance in environment.items():
        atom_tuple = environment_key[:5]
        if atom_tuple not in results_lookup:
            continue
        result = results_lookup[atom_tuple]
        details = atom_details[atom_tuple]
        fisher_z = float(result["fisher_z_val"])
        zeta_score = float(result["zeta_score"])
        if not math.isfinite(zeta_score):
            zeta_score = math.nan
        atom_rows.append(
            {
                "case_id": case_id,
                "case_label": case["label"],
                "metal": case["metal"],
                "role": (
                    "target"
                    if environment_key == target_environment_key
                    else "environment"
                ),
                "chain": result["chain"],
                "residue": result["residue"],
                "seqid_num": result["seqid_num"],
                "seqid_icode": result["seqid_icode"],
                "atom": result["atom"],
                "element": details["element"],
                "symmetry_code": environment_key[5],
                "distance_to_metal": distance,
                "occupancy": details["occupancy"],
                "b_factor": result["b_factor"],
                "difference_map_coefficients": "DELFWT/PHDELWT",
                "difference_sphere_radius": difference_radius,
                "difference_map_global_mean": difference_map_mean,
                "difference_map_global_std": difference_map_std,
                "reference_fisher_mean": global_mean,
                "reference_fisher_std": global_std,
                "fisher_z": fisher_z,
                "raw_correlation": float(np.tanh(fisher_z)),
                "zeta_score": zeta_score,
                **{
                    field_name: values[atom_tuple]
                    for field_name, values in diagnostic_values.items()
                },
                **{
                    field_name: values[atom_tuple]
                    for field_name, values in difference_values.items()
                },
            }
        )

    target_row = next(row for row in atom_rows if row["role"] == "target")
    local_rows = [row for row in atom_rows if row["role"] == "environment"]
    local_b_statistics = calculate_local_b_statistics(
        float(target_row["b_factor"]),
        [float(row["b_factor"]) for row in local_rows],
    )

    summary_row = {
        "case_id": case_id,
        "case_label": case["label"],
        "metal": case["metal"],
        "structure_path": case["structure_path"],
        "mtz_path": case["mtz_path"],
        "map_coefficients": "FWT/PHWT",
        "difference_map_coefficients": "DELFWT/PHDELWT",
        "comparison_basis": "matched model and MTZ",
        "mtz_resolution": resolution,
        "difference_sphere_radius": difference_radius,
        "difference_map_global_mean": difference_map_mean,
        "difference_map_global_std": difference_map_std,
        "iqr_multiplier": IQR_MULTIPLIER,
        "b_lower_bound": b_min,
        "b_upper_bound": b_max,
        "reference_fisher_mean": global_mean,
        "reference_fisher_std": global_std,
        "target_chain": target_row["chain"],
        "target_residue": target_row["residue"],
        "target_seqid_num": target_row["seqid_num"],
        "target_atom": target_row["atom"],
        "target_raw_correlation": target_row["raw_correlation"],
        "target_fisher_z": target_row["fisher_z"],
        "target_zeta": target_row["zeta_score"],
        "target_b_factor": target_row["b_factor"],
        "target_occupancy": target_row["occupancy"],
        "target_experimental_local_mean": target_row[
            "experimental_local_mean"
        ],
        "target_simulated_local_mean": target_row["simulated_local_mean"],
        "target_experimental_local_variance": target_row[
            "experimental_local_variance"
        ],
        "target_simulated_local_variance": target_row[
            "simulated_local_variance"
        ],
        "target_difference_local_mean": target_row[
            "difference_local_mean"
        ],
        "target_difference_local_variance": target_row[
            "difference_local_variance"
        ],
        "target_difference_local_mean_normalized": target_row[
            "difference_local_mean_normalized"
        ],
        "target_difference_local_variance_normalized": target_row[
            "difference_local_variance_normalized"
        ],
        "environment_count": len(local_rows),
        "local_b_count": local_b_statistics["count"],
        "local_b_coverage": local_b_statistics["coverage"],
        "local_b_median": local_b_statistics["median"],
        "target_b_difference_from_local_median": local_b_statistics["difference"],
        "local_b_mad": local_b_statistics["mad"],
        "target_b_robust_z": local_b_statistics["robust_z"],
    }

    print(
        f"target={format_atom_identifier(target_row, True)}, "
        f"correlation={target_row['raw_correlation']:.4f}, "
        f"zeta={target_row['zeta_score']:.4f}"
    )
    return atom_rows, summary_row


def add_deltas(summary_rows):
    original = next(
        row for row in summary_rows if row["case_id"] == "original_zn"
    )
    fields = [
        "target_raw_correlation",
        "target_fisher_z",
        "target_zeta",
        "target_b_factor",
        "target_occupancy",
        "target_experimental_local_mean",
        "target_simulated_local_mean",
        "target_experimental_local_variance",
        "target_simulated_local_variance",
        "target_difference_local_mean",
        "target_difference_local_variance",
        "target_difference_local_mean_normalized",
        "target_difference_local_variance_normalized",
        "local_b_median",
        "target_b_difference_from_local_median",
        "target_b_robust_z",
    ]
    for row in summary_rows:
        for field in fields:
            value = row[field]
            original_value = original[field]
            row[f"{field}_delta_vs_original"] = (
                float(value - original_value)
                if math.isfinite(value) and math.isfinite(original_value)
                else math.nan
            )


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_plots(atom_rows, summary_rows):
    labels = [row["case_label"] for row in summary_rows]
    colors = ["slategray", "darkorange", "seagreen"]

    figure, axes = plt.subplots(2, 2, figsize=(15, 11))
    target_fields = [
        ("target_raw_correlation", "Raw Pearson correlation"),
        ("target_zeta", "Zeta score"),
        ("target_b_factor", "B-factor (A^2)"),
        (
            "target_experimental_local_variance",
            "Experimental local variance (raw map units^2)",
        ),
    ]
    for axis, (field, title) in zip(axes.flat, target_fields):
        values = [row[field] for row in summary_rows]
        bars = axis.bar(labels, values, color=colors)
        axis.bar_label(bars, fmt="%.4g")
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=15)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("6JQX target-site comparison")
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "target_comparison.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(27, 10), squeeze=False)
    for axis, summary in zip(axes.flat, summary_rows):
        rows = sorted(
            [row for row in atom_rows if row["case_id"] == summary["case_id"]],
            key=lambda row: row["zeta_score"],
        )
        values = [row["zeta_score"] for row in rows]
        bar_colors = [
            "crimson"
            if value < -3
            else "darkorange"
            if value < -2
            else "steelblue"
            for value in values
        ]
        bars = axis.barh(
            [format_atom_identifier(row, True) for row in rows],
            values,
            color=bar_colors,
        )
        for bar, row in zip(bars, rows):
            if row["role"] == "target":
                bar.set_edgecolor("black")
                bar.set_linewidth(2.5)
                bar.set_hatch("//")
        axis.axvline(-2, color="darkorange", linestyle="--")
        axis.axvline(-3, color="crimson", linestyle="--")
        axis.set_title(summary["case_label"])
        axis.set_xlabel("Zeta score")
        axis.invert_yaxis()
    figure.suptitle("Local atoms within 4 A of each target")
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "local_zeta_comparison.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(21, 7), squeeze=False)
    for axis, summary in zip(axes.flat, summary_rows):
        rows = [
            row for row in atom_rows if row["case_id"] == summary["case_id"]
        ]
        for row in rows:
            is_target = row["role"] == "target"
            axis.scatter(
                row["experimental_local_variance"],
                row["b_factor"],
                color="crimson" if is_target else "steelblue",
                marker="*" if is_target else "o",
                s=180 if is_target else 45,
            )
            axis.annotate(
                format_atom_identifier(row),
                (row["experimental_local_variance"], row["b_factor"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )
        axis.set_title(summary["case_label"])
        axis.set_xlabel("Experimental local variance (raw map units^2)")
        axis.set_ylabel("B-factor (A^2)")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        os.path.join(
            RESULTS_DIRECTORY, "b_factor_vs_experimental_variance.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(3, 2, figsize=(25, 20), squeeze=False)
    moment_pairs = [
        (
            "experimental_local_mean",
            "simulated_local_mean",
            "Local mean",
            "Raw map units",
        ),
        (
            "experimental_local_variance",
            "simulated_local_variance",
            "Local variance",
            "Raw map units^2",
        ),
    ]
    for row_index, summary in enumerate(summary_rows):
        rows = sorted(
            [row for row in atom_rows if row["case_id"] == summary["case_id"]],
            key=lambda row: row["distance_to_metal"],
        )
        positions = np.arange(len(rows))
        atom_labels = [format_atom_identifier(row) for row in rows]
        for column_index, (exp_key, sim_key, title, x_label) in enumerate(
            moment_pairs
        ):
            axis = axes[row_index, column_index]
            axis.barh(
                positions - 0.18,
                [row[exp_key] for row in rows],
                height=0.36,
                color="steelblue",
                label="Experimental",
            )
            axis.barh(
                positions + 0.18,
                [row[sim_key] for row in rows],
                height=0.36,
                color="darkorange",
                label="Simulated",
            )
            axis.set_yticks(positions, labels=atom_labels)
            axis.invert_yaxis()
            axis.set_title(f"{summary['case_label']} | {title}")
            axis.set_xlabel(x_label)
            axis.legend()
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "local_density_moments.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(15, 11))
    difference_target_fields = [
        (
            "target_difference_local_mean",
            "Difference-map local mean",
            "Raw map units",
        ),
        (
            "target_difference_local_variance",
            "Difference-map local variance",
            "Raw map units^2",
        ),
        (
            "target_difference_local_mean_normalized",
            "Normalized difference-map local mean",
            "Map standard deviations",
        ),
        (
            "target_difference_local_variance_normalized",
            "Normalized difference-map local variance",
            "Map variance units",
        ),
    ]
    for axis, (field, title, y_label) in zip(
        axes.flat,
        difference_target_fields,
    ):
        values = [row[field] for row in summary_rows]
        bars = axis.bar(labels, values, color=colors)
        axis.bar_label(bars, fmt="%.4g")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.set_ylabel(y_label)
        axis.tick_params(axis="x", rotation=15)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("6JQX target difference-map diagnostics")
    figure.tight_layout()
    figure.savefig(
        os.path.join(
            RESULTS_DIRECTORY,
            "difference_map_target_comparison.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(3, 2, figsize=(25, 20), squeeze=False)
    difference_fields = [
        (
            "difference_local_mean_normalized",
            "Normalized local mean",
            "Map standard deviations",
        ),
        (
            "difference_local_variance_normalized",
            "Normalized local variance",
            "Map variance units",
        ),
    ]
    for row_index, summary in enumerate(summary_rows):
        rows = sorted(
            [row for row in atom_rows if row["case_id"] == summary["case_id"]],
            key=lambda row: row["distance_to_metal"],
        )
        positions = np.arange(len(rows))
        atom_labels = [format_atom_identifier(row) for row in rows]
        for column_index, (field, title, x_label) in enumerate(
            difference_fields
        ):
            axis = axes[row_index, column_index]
            bar_colors = [
                "crimson" if row["role"] == "target" else "steelblue"
                for row in rows
            ]
            axis.barh(
                positions,
                [row[field] for row in rows],
                color=bar_colors,
            )
            axis.set_yticks(positions, labels=atom_labels)
            axis.invert_yaxis()
            axis.axvline(0, color="black", linewidth=0.8)
            axis.set_title(f"{summary['case_label']} | {title}")
            axis.set_xlabel(x_label)
    figure.suptitle(
        "DELFWT/PHDELWT moments for atoms within 4 A of each target"
    )
    figure.tight_layout()
    figure.savefig(
        os.path.join(
            RESULTS_DIRECTORY,
            "difference_map_local_moments.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_notes():
    notes_path = os.path.join(RESULTS_DIRECTORY, "README.md")
    with open(notes_path, "w", encoding="utf-8") as file:
        file.write(
            "# 6JQX model comparison\n\n"
            "This comparison uses the original Zn PDB with its original MTZ, "
            "and each model with its matching refined MTZ. Maps use "
            "FWT/PHWT only. Therefore, differences describe each model's "
            "agreement with its associated refined map; they do not isolate "
            "the effect of changing only the atomic model.\n\n"
            "The target sites are original chain A ZN 402, Ca site D:CA "
            "1, and Mg site E:MG 1. These corrected sites correspond to "
            "the original chain-A region.\n\n"
            "Local analysis includes every non-hydrogen atom within 4 A, "
            "including waters and ligands. Zeta reference statistics remain "
            "polymer-only and are calculated independently inside each model.\n\n"
            "Because each zeta value has its own model-specific reference mean "
            "and standard deviation, zeta deltas are descriptive diagnostics, "
            "not an absolute cross-model rank. Raw map amplitudes may also have "
            "different scales between the separately refined MTZ files.\n\n"
            "DELFWT/PHDELWT maps are analysed separately from correlation and "
            "zetta. At every map point, local mean and population variance are "
            "calculated with equal voxel weights inside a spherical window "
            "whose radius is 1.5 times the resolution. Atom values come from "
            "the closest grid point, as proposed by Martin. Raw values and "
            "values normalized by the full-map mean and standard deviation "
            "are saved. They are diagnostics only and do not change ranking.\n"
        )


def main():
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)
    atom_rows = []
    summary_rows = []

    for case_id, case in CASES.items():
        current_atom_rows, summary_row = calculate_case(case_id, case)
        atom_rows.extend(current_atom_rows)
        summary_rows.append(summary_row)

    add_deltas(summary_rows)
    write_csv(os.path.join(RESULTS_DIRECTORY, "atom_statistics.csv"), atom_rows)
    write_csv(
        os.path.join(RESULTS_DIRECTORY, "summary_statistics.csv"), summary_rows
    )
    make_plots(atom_rows, summary_rows)
    write_notes()

    print(f"\nComparison results: {RESULTS_DIRECTORY}")


if __name__ == "__main__":
    main()
