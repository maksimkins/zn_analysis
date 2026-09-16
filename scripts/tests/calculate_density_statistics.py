"""Run simple notebook-style density statistics for selected Zn test cases."""

import csv
import math
import os
import urllib.error
import urllib.request

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from scipy import ndimage


ROOT_DIRECTORY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
TEST_DIRECTORY = os.path.join(ROOT_DIRECTORY, "pdbs", "test")
RESULTS_DIRECTORY = os.path.join(ROOT_DIRECTORY, "scripts", "tests", "results")

TEST_CASES = {
    "6jqx": {
        "file_format": "pdb",
        "target_chain": "A",
        "target_residue": "ZN",
        "target_seqid_num": 402,
        "target_seqid_icode": " ",
        "target_atom": "ZN",
    },
    "5w90": {
        "file_format": "pdb",
        "target_chain": "A",
        "target_residue": "ZN",
        "target_seqid_num": 301,
        "target_seqid_icode": " ",
        "target_atom": "ZN",
    },
    "4q08": {
        "file_format": "pdb",
        "target_chain": "A",
        "target_residue": "ZN",
        "target_seqid_num": 301,
        "target_seqid_icode": " ",
        "target_atom": "ZN",
    },
    "6i47": {
        "file_format": "cif",
        "target_chain": "AAA",
        "target_residue": "ZN",
        "target_seqid_num": 301,
        "target_seqid_icode": " ",
        "target_atom": "ZN",
    },
}

IQR_MULTIPLIERS = [1.0, 1.5, 2.0, 3.0, 1_000_000.0]
ENVIRONMENT_RADIUS = 4.0
PRIMARY_IQR_MULTIPLIER = 1.5
WRITE_DIAGNOSTIC_MAPS = False


# Copied from 02_Computhing_Correlations.ipynb.
def compute_fisher_z_field(rho1, rho2, sigmas_voxels):
    rho1_64 = rho1.astype(np.float64)
    rho2_64 = rho2.astype(np.float64)

    pad_mode = "wrap"

    M_rho1 = ndimage.gaussian_filter(
        rho1_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0
    )
    M_rho2 = ndimage.gaussian_filter(
        rho2_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0
    )

    M_rho1_rho2 = ndimage.gaussian_filter(
        rho1_64 * rho2_64, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0
    )
    M_rho1_sq = ndimage.gaussian_filter(
        rho1_64**2, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0
    )
    M_rho2_sq = ndimage.gaussian_filter(
        rho2_64**2, sigma=sigmas_voxels, mode=pad_mode, truncate=1.0
    )

    numerator = M_rho1_rho2 - (M_rho1 * M_rho2)
    var_rho1 = np.clip(M_rho1_sq - (M_rho1**2), 0, None)
    var_rho2 = np.clip(M_rho2_sq - (M_rho2**2), 0, None)

    denominator = np.sqrt(var_rho1 * var_rho2)

    epsilon = 1e-10
    raw_correlation = numerator / (denominator + epsilon)
    raw_correlation = np.clip(raw_correlation, -0.9999, 0.9999)

    fisher_z_field = np.arctanh(raw_correlation)

    # The call site passes rho1=simulated and rho2=experimental.
    diagnostic_fields = {
        "simulated_local_mean": M_rho1.astype(np.float32),
        "experimental_local_mean": M_rho2.astype(np.float32),
        "simulated_local_variance": var_rho1.astype(np.float32),
        "experimental_local_variance": var_rho2.astype(np.float32),
        "local_covariance": numerator.astype(np.float32),
        "pearson_denominator": denominator.astype(np.float32),
    }

    return fisher_z_field.astype(np.float32), diagnostic_fields


# Copied from 03_Calculate_Z_Scores.ipynb.
def calculate_all_zeta_scores(structure, corr_grid, iqr_multiplier=1.5):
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
                baseline_candidates.append(
                    {"fisher_z": fisher_z, "b_iso": atom.b_iso}
                )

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


def format_atom_identifier(row, include_b_and_occupancy=False):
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
    if include_b_and_occupancy:
        label += (
            f" | B={float(row['b_factor']):.2f} A^2, "
            f"occ={float(row['occupancy']):.2f}"
        )
    return label


def _rows_for_primary_iqr(all_atom_rows):
    return [
        row
        for row in all_atom_rows
        if float(row["iqr_multiplier"]) == PRIMARY_IQR_MULTIPLIER
    ]


def make_plots(all_atom_rows, all_summary_rows):
    primary_rows = _rows_for_primary_iqr(all_atom_rows)
    available_pdb_ids = [
        pdb_id
        for pdb_id in TEST_CASES
        if any(row["pdb_id"] == pdb_id for row in primary_rows)
    ]
    if not available_pdb_ids:
        return

    figure, axes = plt.subplots(2, 2, figsize=(24, 17), squeeze=False)
    for axis, pdb_id in zip(axes.flat, available_pdb_ids):
        rows = sorted(
            [row for row in primary_rows if row["pdb_id"] == pdb_id],
            key=lambda row: row["zeta_score"],
        )
        labels = [format_atom_identifier(row, True) for row in rows]
        values = [row["zeta_score"] for row in rows]
        colors = [
            "crimson"
            if value < -3
            else "darkorange"
            if value < -2
            else "steelblue"
            for value in values
        ]
        bars = axis.barh(labels, values, color=colors)
        for bar, row in zip(bars, rows):
            if row["role"] == "target":
                bar.set_edgecolor("black")
                bar.set_linewidth(2.5)
                bar.set_hatch("//")
        axis.axvline(-2, color="darkorange", linestyle="--", linewidth=1)
        axis.axvline(-3, color="crimson", linestyle="--", linewidth=1)
        axis.set_title(f"{pdb_id.upper()} | 4 A around target")
        axis.set_xlabel("Zeta score")
        axis.invert_yaxis()
    for axis in list(axes.flat)[len(available_pdb_ids) :]:
        axis.set_visible(False)
    figure.suptitle(
        f"Local-environment zeta scores (IQR = {PRIMARY_IQR_MULTIPLIER})"
    )
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "zetta.png"), dpi=300, bbox_inches="tight"
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(24, 17), squeeze=False)
    for axis, pdb_id in zip(axes.flat, available_pdb_ids):
        rows = sorted(
            [row for row in primary_rows if row["pdb_id"] == pdb_id],
            key=lambda row: row["raw_correlation"],
        )
        labels = [format_atom_identifier(row, True) for row in rows]
        colors = [
            "crimson" if row["role"] == "target" else "steelblue" for row in rows
        ]
        axis.barh(
            labels, [row["raw_correlation"] for row in rows], color=colors
        )
        axis.set_title(f"{pdb_id.upper()} | 4 A around target")
        axis.set_xlabel("Raw Pearson correlation (higher is better)")
        axis.set_xlim(-1.0, 1.0)
        axis.invert_yaxis()
    for axis in list(axes.flat)[len(available_pdb_ids) :]:
        axis.set_visible(False)
    figure.suptitle(
        f"Local-environment raw correlation (IQR = {PRIMARY_IQR_MULTIPLIER})"
    )
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "raw_correlation.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(20, 16), squeeze=False)
    for axis, pdb_id in zip(axes.flat, available_pdb_ids):
        rows = [row for row in primary_rows if row["pdb_id"] == pdb_id]
        for row in rows:
            is_target = row["role"] == "target"
            axis.scatter(
                row["experimental_local_variance"],
                row["b_factor"],
                color="crimson" if is_target else "steelblue",
                marker="*" if is_target else "o",
                s=160 if is_target else 45,
                zorder=3 if is_target else 2,
            )
            axis.annotate(
                format_atom_identifier(row),
                (row["experimental_local_variance"], row["b_factor"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )
        axis.set_title(pdb_id.upper())
        axis.set_xlabel("Experimental local variance (raw map units^2)")
        axis.set_ylabel("Atomic B-factor (A^2)")
        axis.grid(alpha=0.25)
    for axis in list(axes.flat)[len(available_pdb_ids) :]:
        axis.set_visible(False)
    figure.suptitle("B-factor versus raw experimental local variance")
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "b_factor_vs_experimental_variance.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(
        len(available_pdb_ids), 2, figsize=(24, 6 * len(available_pdb_ids)), squeeze=False
    )
    for row_index, pdb_id in enumerate(available_pdb_ids):
        rows = sorted(
            [row for row in primary_rows if row["pdb_id"] == pdb_id],
            key=lambda row: row["distance_to_zn"],
        )
        positions = np.arange(len(rows))
        labels = [format_atom_identifier(row) for row in rows]
        for column_index, (experimental_key, simulated_key, title) in enumerate(
            [
                (
                    "experimental_local_mean",
                    "simulated_local_mean",
                    "Local mean",
                ),
                (
                    "experimental_local_variance",
                    "simulated_local_variance",
                    "Local variance",
                ),
            ]
        ):
            axis = axes[row_index, column_index]
            height = 0.36
            axis.barh(
                positions - height / 2,
                [row[experimental_key] for row in rows],
                height=height,
                color="steelblue",
                label="Experimental",
            )
            axis.barh(
                positions + height / 2,
                [row[simulated_key] for row in rows],
                height=height,
                color="darkorange",
                label="Simulated",
            )
            axis.set_yticks(positions, labels=labels)
            axis.invert_yaxis()
            axis.set_title(f"{pdb_id.upper()} | {title}")
            axis.set_xlabel("Raw map units" if column_index == 0 else "Raw map units^2")
            axis.legend()
    figure.suptitle("Experimental and simulated local density moments")
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "local_density_moments.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(20, 6), squeeze=False)
    sensitivity_fields = [
        ("target_zeta", "Target zeta score"),
        ("reference_fisher_mean", "Reference Fisher-z mean"),
        ("reference_fisher_std", "Reference Fisher-z standard deviation"),
    ]
    multiplier_labels = [
        "No filter" if multiplier >= 1_000_000 else f"{multiplier:g}"
        for multiplier in IQR_MULTIPLIERS
    ]
    for axis, (field, title) in zip(axes.flat, sensitivity_fields):
        for pdb_id in available_pdb_ids:
            rows_by_multiplier = {
                float(row["iqr_multiplier"]): row
                for row in all_summary_rows
                if row["pdb_id"] == pdb_id
            }
            values = [
                rows_by_multiplier.get(multiplier, {}).get(field, math.nan)
                for multiplier in IQR_MULTIPLIERS
            ]
            axis.plot(
                np.arange(len(IQR_MULTIPLIERS)),
                values,
                marker="o",
                label=pdb_id.upper(),
            )
        axis.set_xticks(np.arange(len(IQR_MULTIPLIERS)), multiplier_labels)
        axis.set_xlabel("B-factor IQR multiplier")
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle("Zeta-reference sensitivity to the B-factor filter")
    figure.tight_layout()
    figure.savefig(
        os.path.join(RESULTS_DIRECTORY, "hyper_param_zetta.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():

    all_atom_rows = []
    all_summary_rows = []
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)

    for pdb_id, test_case in TEST_CASES.items():
        print(f"\n===== {pdb_id.upper()} =====")

        file_format = test_case["file_format"]
        output_dir = os.path.join(TEST_DIRECTORY, pdb_id)
        os.makedirs(output_dir, exist_ok=True)

        structure_path = os.path.join(output_dir, f"{pdb_id}.{file_format}")
        mtz_map_path = os.path.join(output_dir, f"{pdb_id}_map.mtz")
        map_2fo_fc_path = os.path.join(
            output_dir, f"{pdb_id}_map_2fo_fc_map.ccp4"
        )
        simulated_map_path = os.path.join(
            output_dir, f"{pdb_id}_simulated_aligned_with_exp.ccp4"
        )
        fisher_z_map_path = os.path.join(
            output_dir, f"{pdb_id}_map_fisher_z.ccp4"
        )

        # Structure download: copied from notebook 01, placed in case loop.
        if not os.path.exists(structure_path):
            url = f"https://files.rcsb.org/download/{pdb_id}.{file_format}"

            try:
                print(f"Downloading {pdb_id.upper()} from {url}...")
                urllib.request.urlretrieve(url, structure_path)
                print(f"Success! Saved to: {structure_path}")
            except urllib.error.HTTPError as error:
                print(
                    f"HTTP Error: {error.code}. The ID '{pdb_id}' might not "
                    f"exist or lacks a .{file_format} file."
                )
                continue
            except Exception as error:
                print(f"An error occurred: {error}")
                continue
        else:
            print(f"Using existing structure: {structure_path}")

        # MTZ download: copied from notebook 01, placed in case loop.
        if not os.path.exists(mtz_map_path):
            url_mtz = (
                f"https://www.ebi.ac.uk/pdbe/coordinates/files/{pdb_id}_map.mtz"
            )

            print(f"Fetching X-ray MTZ for {pdb_id}...")
            try:
                response = requests.get(url_mtz, stream=True)
                if response.status_code == 200:
                    with open(mtz_map_path, "wb") as file:
                        file.write(response.content)
                    print("X-ray MTZ download complete.\n")
                else:
                    print(
                        f"Error: Could not find MTZ for {pdb_id}. "
                        f"HTTP Status: {response.status_code}\n"
                    )
                    continue
            except Exception as error:
                print(f"MTZ download failed for {pdb_id}: {error}")
                continue
        else:
            print(f"Using existing MTZ: {mtz_map_path}")

        try:
            # Experimental map: copied from notebook 01.
            mtz = gemmi.read_mtz_file(mtz_map_path)
            grid = mtz.transform_f_phi_to_map("FWT", "PHWT", sample_rate=3.0)

            out_map = gemmi.Ccp4Map()
            out_map.grid = grid
            out_map.update_ccp4_header()
            out_map.write_ccp4_map(map_2fo_fc_path)
            print(f"Experimental map written: {map_2fo_fc_path}")

            # Raw artificial map: copied from notebook 01, no added blur/B-factor.
            structure = gemmi.read_structure(structure_path)
            experimental_map = gemmi.read_ccp4_map(map_2fo_fc_path)
            exp_grid = experimental_map.grid

            dencalc = gemmi.DensityCalculatorX()

            d_min = structure.resolution
            if np.isnan(d_min) or d_min <= 0:
                print("Warning: Resolution not found in PDB. Defaulting to 2.5 A")
                d_min = 2.5
            dencalc.d_min = d_min

            dencalc.grid.set_size(exp_grid.nu, exp_grid.nv, exp_grid.nw)
            dencalc.grid.set_unit_cell(exp_grid.unit_cell)
            dencalc.grid.spacegroup = exp_grid.spacegroup
            dencalc.grid.fill(0.0)

            assert exp_grid.shape == dencalc.grid.shape, (
                f"Shape mismatch! Exp: {exp_grid.shape}, Sim: {dencalc.grid.shape}"
            )
            assert (
                exp_grid.unit_cell.parameters == dencalc.grid.unit_cell.parameters
            ), "Unit cell parameters do not match!"
            assert (
                exp_grid.spacegroup == dencalc.grid.spacegroup
            ), "Space groups do not match!"
            print(
                f"Alignment Verified. Grid shape {dencalc.grid.shape} is ready "
                "for element-wise multiplication."
            )

            dencalc.add_model_density_to_grid(structure[0])
            dencalc.grid.symmetrize_sum()

            ccp4 = gemmi.Ccp4Map()
            ccp4.grid = dencalc.grid
            ccp4.update_ccp4_header()
            ccp4.write_ccp4_map(simulated_map_path)

            map_check = gemmi.read_ccp4_map(simulated_map_path)
            assert exp_grid.shape == map_check.grid.shape, (
                f"Shape mismatch! Exp: {exp_grid.shape}, Sim: {map_check.grid.shape}"
            )
            print(f"Artificial map written: {simulated_map_path}")

            # Correlation map: same code and parameters as notebook 02.
            simulated_map = gemmi.read_ccp4_map(simulated_map_path)
            simulated_grid = simulated_map.grid

            experimental_array = np.array(exp_grid, copy=False)
            simulated_array = np.array(simulated_grid, copy=False)

            resolution = structure.resolution
            if np.isnan(resolution) or resolution <= 0:
                resolution = 2.5

            sigma_angstroms = 1.5 * resolution
            spacing_u, spacing_v, spacing_w = exp_grid.spacing
            sigmas_voxels = (
                sigma_angstroms / spacing_u,
                sigma_angstroms / spacing_v,
                sigma_angstroms / spacing_w,
            )

            fisher_z_field, diagnostic_fields = compute_fisher_z_field(
                simulated_array, experimental_array, sigmas_voxels
            )

            solvent_grid = gemmi.FloatGrid(exp_grid.nu, exp_grid.nv, exp_grid.nw)
            solvent_grid.set_unit_cell(exp_grid.unit_cell)
            solvent_grid.spacegroup = exp_grid.spacegroup

            masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac)
            masker.put_mask_on_float_grid(solvent_grid, structure[0])
            solvent_grid.symmetrize_max()

            solvent_mask_array = np.array(solvent_grid, copy=False)
            solvent_mask_array[:] = 1.0 - solvent_mask_array
            fisher_z_field[solvent_mask_array < 0.5] = 0.0

            fisher_z_map = gemmi.read_ccp4_map(map_2fo_fc_path)
            fisher_z_array = np.array(fisher_z_map.grid, copy=False)
            fisher_z_array[:] = fisher_z_field
            fisher_z_map.update_ccp4_header(2, True)
            fisher_z_map.write_ccp4_map(fisher_z_map_path)
            print(f"Fisher-z map written: {fisher_z_map_path}")

            target_tuple = (
                test_case["target_chain"],
                test_case["target_residue"],
                test_case["target_seqid_num"],
                test_case["target_seqid_icode"],
                test_case["target_atom"],
            )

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
            # Keep waters/ligands locally; exclude only H/D. The zeta reference
            # population remains polymer-only in calculate_all_zeta_scores().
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
                symmetry_code = nearest_image.symmetry_code()
                if distance > ENVIRONMENT_RADIUS + 1e-3:
                    raise ValueError(
                        f"Neighbor-search distance {distance:.3f} A exceeds "
                        f"the {ENVIRONMENT_RADIUS:.1f} A radius for {atom_tuple}"
                    )
                environment_key = atom_tuple + (symmetry_code,)
                if (
                    environment_key not in environment
                    or distance < environment[environment_key]
                ):
                    environment[environment_key] = distance
            target_environment_key = target_tuple + ("1_555",)
            environment[target_environment_key] = 0.0

            diagnostic_values = {}
            for field_name, field_values in diagnostic_fields.items():
                diagnostic_map = gemmi.read_ccp4_map(map_2fo_fc_path)
                diagnostic_array = np.array(diagnostic_map.grid, copy=False)
                diagnostic_array[:] = field_values
                diagnostic_map.update_ccp4_header(2, True)

                diagnostic_values[field_name] = {
                    atom_tuple: float(
                        diagnostic_map.grid.interpolate_value(details["position"])
                    )
                    for atom_tuple, details in atom_details.items()
                }

                if WRITE_DIAGNOSTIC_MAPS:
                    diagnostic_map_path = os.path.join(
                        output_dir, f"{pdb_id}_{field_name}.ccp4"
                    )
                    diagnostic_map.write_ccp4_map(diagnostic_map_path)
                    print(f"Diagnostic map written: {diagnostic_map_path}")

            corr_map = gemmi.read_ccp4_map(fisher_z_map_path)
            corr_grid = corr_map.grid

            for iqr_multiplier in IQR_MULTIPLIERS:
                global_mean, global_std, results, b_min, b_max = (
                    calculate_all_zeta_scores(
                        structure, corr_grid, iqr_multiplier=iqr_multiplier
                    )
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

                current_rows = []
                for environment_key, distance in environment.items():
                    atom_tuple = environment_key[:5]
                    symmetry_code = environment_key[5]
                    if atom_tuple not in results_lookup:
                        continue
                    result = results_lookup[atom_tuple]
                    details = atom_details[atom_tuple]
                    fisher_z = float(result["fisher_z_val"])
                    current_rows.append(
                        {
                            "pdb_id": pdb_id,
                            "iqr_multiplier": iqr_multiplier,
                            "b_lower_bound": b_min,
                            "b_upper_bound": b_max,
                            "reference_fisher_mean": global_mean,
                            "reference_fisher_std": global_std,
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
                            "symmetry_code": symmetry_code,
                            "distance_to_zn": distance,
                            "occupancy": details["occupancy"],
                            "b_factor": result["b_factor"],
                            "fisher_z": fisher_z,
                            "raw_correlation": float(np.tanh(fisher_z)),
                            "zeta_score": float(result["zeta_score"]),
                            **{
                                field_name: values[atom_tuple]
                                for field_name, values in diagnostic_values.items()
                            },
                        }
                    )

                correlations = [
                    row["raw_correlation"]
                    for row in current_rows
                    if math.isfinite(row["raw_correlation"])
                ]
                zetas = [
                    row["zeta_score"]
                    for row in current_rows
                    if math.isfinite(row["zeta_score"])
                ]
                for row in current_rows:
                    row["correlation_rank"] = (
                        1
                        + sum(
                            value > row["raw_correlation"] for value in correlations
                        )
                        if math.isfinite(row["raw_correlation"])
                        else math.nan
                    )
                    row["zeta_rank"] = (
                        1 + sum(value > row["zeta_score"] for value in zetas)
                        if math.isfinite(row["zeta_score"])
                        else math.nan
                    )

                all_atom_rows.extend(current_rows)

                correlation_array = np.array(correlations, dtype=float)
                zeta_array = np.array(zetas, dtype=float)
                target_row = next(
                    row for row in current_rows if row["role"] == "target"
                )
                local_rows = [
                    row for row in current_rows if row["role"] == "environment"
                ]
                local_b_values = np.array(
                    [
                        row["b_factor"]
                        for row in local_rows
                        if math.isfinite(row["b_factor"])
                    ],
                    dtype=float,
                )
                local_b_coverage = (
                    len(local_b_values) / len(local_rows) if local_rows else math.nan
                )
                local_b_median = (
                    float(np.median(local_b_values))
                    if len(local_b_values)
                    else math.nan
                )
                local_b_mad = (
                    float(np.median(np.abs(local_b_values - local_b_median)))
                    if len(local_b_values)
                    else math.nan
                )
                local_b_difference = (
                    float(target_row["b_factor"] - local_b_median)
                    if math.isfinite(local_b_median)
                    else math.nan
                )
                local_b_ratio = (
                    float(target_row["b_factor"] / local_b_median)
                    if math.isfinite(local_b_median) and local_b_median != 0
                    else math.nan
                )
                local_b_robust_z = (
                    float(local_b_difference / (1.4826 * local_b_mad))
                    if len(local_b_values) >= 3
                    and math.isfinite(local_b_mad)
                    and local_b_mad > 0
                    else math.nan
                )
                all_summary_rows.append(
                    {
                        "pdb_id": pdb_id,
                        "iqr_multiplier": iqr_multiplier,
                        "target_chain": target_row["chain"],
                        "target_residue": target_row["residue"],
                        "target_seqid_num": target_row["seqid_num"],
                        "target_seqid_icode": target_row["seqid_icode"],
                        "target_atom": target_row["atom"],
                        "environment_count": len(current_rows),
                        "reference_fisher_mean": global_mean,
                        "reference_fisher_std": global_std,
                        "target_raw_correlation": target_row["raw_correlation"],
                        "target_fisher_z": target_row["fisher_z"],
                        "target_zeta": target_row["zeta_score"],
                        "target_b_factor": target_row["b_factor"],
                        "target_occupancy": target_row["occupancy"],
                        "local_b_count": len(local_b_values),
                        "local_b_coverage": local_b_coverage,
                        "local_b_median": local_b_median,
                        "local_b_difference": local_b_difference,
                        "local_b_ratio": local_b_ratio,
                        "local_b_mad": local_b_mad,
                        "local_b_robust_z": local_b_robust_z,
                        "correlation_count": len(correlation_array),
                        "correlation_mean": np.mean(correlation_array),
                        "correlation_std": (
                            np.std(correlation_array, ddof=1)
                            if len(correlation_array) > 1
                            else math.nan
                        ),
                        "correlation_median": np.median(correlation_array),
                        "correlation_min": np.min(correlation_array),
                        "correlation_max": np.max(correlation_array),
                        "zeta_count": len(zeta_array),
                        "zeta_mean": np.mean(zeta_array),
                        "zeta_std": (
                            np.std(zeta_array, ddof=1)
                            if len(zeta_array) > 1
                            else math.nan
                        ),
                        "zeta_median": np.median(zeta_array),
                        "zeta_min": np.min(zeta_array),
                        "zeta_max": np.max(zeta_array),
                    }
                )

                print(
                    f"IQR {iqr_multiplier}: target {target_row['chain']}:"
                    f"{target_row['residue']} {target_row['seqid_num']}"
                    f"{target_row['seqid_icode'].strip()} {target_row['atom']}, "
                    "correlation "
                    f"{target_row['raw_correlation']:.4f}, target zeta "
                    f"{target_row['zeta_score']:.4f}"
                )

        except Exception as error:
            print(f"Failed to process {pdb_id}: {error}")
            continue

    atom_output_path = os.path.join(RESULTS_DIRECTORY, "atom_statistics.csv")
    summary_output_path = os.path.join(
        RESULTS_DIRECTORY, "summary_statistics.csv"
    )

    if all_atom_rows:
        with open(atom_output_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=all_atom_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_atom_rows)

    if all_summary_rows:
        with open(summary_output_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=all_summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_summary_rows)

    if all_atom_rows and all_summary_rows:
        make_plots(all_atom_rows, all_summary_rows)

    print(f"\nAtom statistics: {atom_output_path}")
    print(f"Summary statistics: {summary_output_path}")


if __name__ == "__main__":
    main()
