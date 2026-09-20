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

from density.correlation import compute_fisher_z_field
from density.scoring import calculate_all_zeta_scores


CASE_DIRECTORY = os.path.join(ROOT_DIRECTORY, "pdbs", "test", "6jqx")
RESULTS_DIRECTORY = os.path.join(
    ROOT_DIRECTORY, "scripts", "tests", "results", "comparison"
)

ENVIRONMENT_RADIUS = 4.0
IQR_MULTIPLIER = 1.5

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


def make_grid(field, reference_grid):
    grid = gemmi.FloatGrid(
        reference_grid.nu, reference_grid.nv, reference_grid.nw
    )
    grid.set_unit_cell(reference_grid.unit_cell)
    grid.spacegroup = reference_grid.spacegroup
    grid_array = np.array(grid, copy=False)
    grid_array[:] = field
    return grid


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


def find_environment(structure, target_tuple):
    target_position = None
    atom_details = {}

    for cra in structure[0].all():
        atom_tuple = (
            cra.chain.name,
            cra.residue.name,
            cra.residue.seqid.num,
            cra.residue.seqid.icode,
            cra.atom.name,
        )
        atom_details[atom_tuple] = {
            "element": cra.atom.element.name,
            "occupancy": cra.atom.occ,
            "position": cra.atom.pos,
        }
        if atom_tuple == target_tuple:
            target_position = cra.atom.pos

    if target_position is None:
        raise ValueError(f"Target atom not found: {target_tuple}")

    search = gemmi.NeighborSearch(
        structure[0], structure.cell, ENVIRONMENT_RADIUS
    )
    # Waters and ligands stay in the local environment. Only H/D are excluded.
    search.populate(include_h=False)
    nearby_marks = search.find_atoms(
        target_position, "\0", radius=ENVIRONMENT_RADIUS
    )

    environment = {}
    for mark in nearby_marks:
        cra = mark.to_cra(structure[0])
        atom_tuple = (
            cra.chain.name,
            cra.residue.name,
            cra.residue.seqid.num,
            cra.residue.seqid.icode,
            cra.atom.name,
        )
        nearest_image = structure.cell.find_nearest_pbc_image(
            target_position, cra.atom.pos, mark.image_idx
        )
        distance = nearest_image.dist()
        if distance > ENVIRONMENT_RADIUS + 1e-3:
            raise ValueError(
                f"Neighbor distance {distance:.3f} A exceeds "
                f"{ENVIRONMENT_RADIUS:.1f} A for {atom_tuple}"
            )
        environment_key = atom_tuple + (nearest_image.symmetry_code(),)
        if (
            environment_key not in environment
            or distance < environment[environment_key]
        ):
            environment[environment_key] = distance

    target_environment_key = target_tuple + ("1_555",)
    environment[target_environment_key] = 0.0
    return environment, target_environment_key, atom_details


def calculate_case(case_id, case):
    print(f"\n===== {case['label']} =====")
    for path in (case["structure_path"], case["mtz_path"]):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    structure = gemmi.read_structure(case["structure_path"])
    mtz = gemmi.read_mtz_file(case["mtz_path"])
    experimental_grid = mtz.transform_f_phi_to_map(
        "FWT", "PHWT", sample_rate=3.0
    )

    density_calculator = gemmi.DensityCalculatorX()
    density_calculator.d_min = mtz.resolution_high()
    density_calculator.grid.set_size(
        experimental_grid.nu, experimental_grid.nv, experimental_grid.nw
    )
    density_calculator.grid.set_unit_cell(experimental_grid.unit_cell)
    density_calculator.grid.spacegroup = experimental_grid.spacegroup
    density_calculator.grid.fill(0.0)
    density_calculator.add_model_density_to_grid(structure[0])
    density_calculator.grid.symmetrize_sum()
    simulated_grid = density_calculator.grid

    experimental_array = np.array(experimental_grid, copy=False)
    simulated_array = np.array(simulated_grid, copy=False)
    sigma_angstroms = 1.5 * mtz.resolution_high()
    spacing_u, spacing_v, spacing_w = experimental_grid.spacing
    sigmas_voxels = (
        sigma_angstroms / spacing_u,
        sigma_angstroms / spacing_v,
        sigma_angstroms / spacing_w,
    )

    fisher_z_field, diagnostic_fields = compute_fisher_z_field(
        simulated_array, experimental_array, sigmas_voxels
    )

    solvent_grid = gemmi.FloatGrid(
        experimental_grid.nu, experimental_grid.nv, experimental_grid.nw
    )
    solvent_grid.set_unit_cell(experimental_grid.unit_cell)
    solvent_grid.spacegroup = experimental_grid.spacegroup
    masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac)
    masker.put_mask_on_float_grid(solvent_grid, structure[0])
    solvent_grid.symmetrize_max()
    solvent_mask_array = np.array(solvent_grid, copy=False)
    solvent_mask_array[:] = 1.0 - solvent_mask_array
    fisher_z_field[solvent_mask_array < 0.5] = 0.0

    environment, target_environment_key, atom_details = find_environment(
        structure, case["target"]
    )
    local_atom_tuples = {key[:5] for key in environment}

    diagnostic_values = {}
    for field_name, field in diagnostic_fields.items():
        field_grid = make_grid(field, experimental_grid)
        diagnostic_values[field_name] = {
            atom_tuple: float(
                field_grid.interpolate_value(atom_details[atom_tuple]["position"])
            )
            for atom_tuple in local_atom_tuples
        }

    fisher_z_grid = make_grid(fisher_z_field, experimental_grid)
    global_mean, global_std, results, b_min, b_max = calculate_all_zeta_scores(
        structure, fisher_z_grid, iqr_multiplier=IQR_MULTIPLIER
    )
    results_lookup = {
        (
            result["chain"],
            result["residue"],
            result["seqid_num"],
            result["seqid_icode"],
            result["atom"],
        ): result
        for result in results
    }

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
                "reference_fisher_mean": global_mean,
                "reference_fisher_std": global_std,
                "fisher_z": fisher_z,
                "raw_correlation": float(np.tanh(fisher_z)),
                "zeta_score": zeta_score,
                **{
                    field_name: values[atom_tuple]
                    for field_name, values in diagnostic_values.items()
                },
            }
        )

    target_row = next(row for row in atom_rows if row["role"] == "target")
    local_rows = [row for row in atom_rows if row["role"] == "environment"]
    local_b_values = np.array(
        [
            row["b_factor"]
            for row in local_rows
            if math.isfinite(row["b_factor"])
        ],
        dtype=float,
    )
    local_b_median = (
        float(np.median(local_b_values)) if len(local_b_values) else math.nan
    )
    local_b_mad = (
        float(np.median(np.abs(local_b_values - local_b_median)))
        if len(local_b_values)
        else math.nan
    )
    target_b_difference = (
        float(target_row["b_factor"] - local_b_median)
        if math.isfinite(local_b_median)
        else math.nan
    )
    target_b_robust_z = (
        float(target_b_difference / (1.4826 * local_b_mad))
        if len(local_b_values) >= 3 and local_b_mad > 0
        else math.nan
    )

    summary_row = {
        "case_id": case_id,
        "case_label": case["label"],
        "metal": case["metal"],
        "structure_path": case["structure_path"],
        "mtz_path": case["mtz_path"],
        "map_coefficients": "FWT/PHWT",
        "comparison_basis": "matched model and MTZ",
        "mtz_resolution": mtz.resolution_high(),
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
        "environment_count": len(local_rows),
        "local_b_count": len(local_b_values),
        "local_b_coverage": (
            len(local_b_values) / len(local_rows) if local_rows else math.nan
        ),
        "local_b_median": local_b_median,
        "target_b_difference_from_local_median": target_b_difference,
        "local_b_mad": local_b_mad,
        "target_b_robust_z": target_b_robust_z,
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
            "DELFWT/PHDELWT analysis is intentionally excluded from this step.\n"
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
