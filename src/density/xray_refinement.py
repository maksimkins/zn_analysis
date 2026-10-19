import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import urllib.request

import gemmi
import numpy as np


def download_if_missing(url: str, path: Path) -> None:
    if path.exists():
        if path.stat().st_size == 0:
            raise ValueError(f"Empty cached input: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".download")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            request = urllib.request.Request(url, headers={"User-Agent": "zn-analysis"})
            with urllib.request.urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, output)
        if temporary_path.stat().st_size == 0:
            raise ValueError(f"Empty download: {url}")
        if not path.exists():
            temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def convert_reflections(path: Path, output_path: Path) -> gemmi.Mtz:
    blocks = [block for block in gemmi.as_refln_blocks(gemmi.cif.read(str(path)))
              if block.is_merged()]
    if len(blocks) != 1:
        raise ValueError("Expected one merged reflection block; select a dataset manually.")
    mtz = gemmi.CifToMtz().convert_block_to_mtz(blocks[0])
    if mtz.nreflections == 0:
        raise ValueError("No reflections in the deposited structure-factor file.")
    mtz.write_to_file(str(output_path))
    return mtz


def check_observation_columns(mtz: gemmi.Mtz, prefer_intensity: bool) -> tuple[list[str], list[str]]:
    from servalcat.xtal.sigmaa import decide_mtz_labels

    labels = list(decide_mtz_labels(mtz, prefer_intensity=prefer_intensity))
    has_free = len(labels) in (3, 5)
    observation_labels = labels[:-1] if has_free else labels
    observed = np.zeros(mtz.nreflections, dtype=bool)
    for index in range(0, len(observation_labels), 2):
        values = mtz.column_with_label(observation_labels[index]).array
        sigmas = mtz.column_with_label(observation_labels[index + 1]).array
        observed |= np.isfinite(values) & np.isfinite(sigmas) & (sigmas > 0)
    if not observed.any():
        raise ValueError("No finite observations with positive uncertainties.")
    warnings = []
    unselected_flags = [column.label for column in mtz.columns
                        if column.type == "I" and "free" in column.label.lower()]
    if not has_free and unselected_flags:
        raise ValueError("Invalid deposited free flags or unrecognized flag labels. "
                         "Resolve explicitly; flags were not replaced or removed.")
    if has_free:
        flags = mtz.column_with_label(labels[-1]).array[observed]
        if (not np.isfinite(flags).all() or not np.equal(flags, np.rint(flags)).all()
                or len(np.unique(flags)) < 2):
            raise ValueError("Invalid deposited free flags. Resolve explicitly; flags were not replaced or removed.")
    else:
        warnings.append("No deposited free flags: independent R-free validation is unavailable.")
    return labels, warnings


def site_position(structure: gemmi.Structure, site_path: str) -> list[float]:
    parts = site_path.strip("/").split("/")
    if len(parts) != 4:
        raise ValueError("Site path must be /model/chain/sequence/atom, e.g. /1/A/101/ZN.")
    model_id, chain_id, sequence, atom_name = parts
    sequence_id = gemmi.SeqId(sequence)
    matches = [atom for model in structure if str(model.num) == model_id
               for chain in model if chain.name == chain_id
               for residue in chain if residue.seqid == sequence_id
               for atom in residue if atom.name.strip() == atom_name]
    if len(matches) != 1:
        raise ValueError(f"Site {site_path} matches {len(matches)} atoms; select an unambiguous site.")
    atom = matches[0]
    return [atom.pos.x, atom.pos.y, atom.pos.z]


def validate_refined_outputs(run_directory: Path) -> tuple[Path, Path]:
    model_path = run_directory / "refined.mmcif"
    mtz_path = run_directory / "refined.mtz"
    structure = gemmi.read_structure(str(model_path))
    if len(structure) != 1 or structure[0].count_atom_sites() == 0:
        raise ValueError("Refinement did not produce a nonempty, single-model structure.")
    mtz = gemmi.read_mtz_file(str(mtz_path))
    if (gemmi.find_spacegroup_by_name(structure.spacegroup_hm) != mtz.spacegroup
            or not structure.cell.is_similar(mtz.cell, 0.01, 0.2)):
        raise ValueError("Refined model and output maps have inconsistent cell or symmetry.")
    for amplitude, phase in (("FWT", "PHWT"), ("DELFWT", "PHDELWT")):
        values = mtz.column_with_label(amplitude).array
        phases = mtz.column_with_label(phase).array
        if not (np.isfinite(values) & np.isfinite(phases)).any():
            raise ValueError(f"No finite coefficients for {amplitude}/{phase}.")
    with (run_directory / "refined_stats.json").open(encoding="utf-8") as source:
        if not json.load(source):
            raise ValueError("Empty refinement statistics.")
    return model_path, mtz_path


def run_refined_review(pdb_id: str, project_directory: str, run_directory: str,
                       site_path: str | None = None, ncycle: int = 10,
                       prefer_intensity: bool = True, timeout: int = 3600) -> dict[str, Any]:
    """Run the supplied anisotropic protocol; never overwrite inputs or older runs."""
    pdb_id = pdb_id.lower()
    if not re.fullmatch(r"[0-9][a-z0-9]{3}", pdb_id):
        raise ValueError("Expected a four-character PDB accession, e.g. 2pve.")
    if isinstance(ncycle, bool) or not isinstance(ncycle, int) or ncycle < 1:
        raise ValueError("ncycle must be a positive integer.")
    project = Path(project_directory).resolve()
    run = Path(run_directory).resolve()
    run.mkdir(parents=True, exist_ok=True)
    if any((run / name).exists() for name in ("inputs", "refined.mmcif", "refined.mtz", "refined_stats.json")):
        raise FileExistsError("Use a new run directory; previous or partial outputs are preserved.")
    status_path = run / "review.json"
    status: dict[str, Any] = {"pdb_id": pdb_id, "site_path": site_path, "status": "running"}
    # Exclusive creation rejects accidental reuse, including failed or partial runs.
    with status_path.open("x", encoding="utf-8") as output:
        json.dump(status, output, indent=2)
    try:
        cache = project / "pdbs" / "test" / pdb_id
        model_source = cache / f"{pdb_id}.cif"
        reflections_source = cache / f"{pdb_id}-sf.cif"
        download_if_missing(f"https://files.rcsb.org/download/{pdb_id}.cif", model_source)
        download_if_missing(f"https://files.rcsb.org/download/{pdb_id}-sf.cif", reflections_source)
        inputs = run / "inputs"
        inputs.mkdir()
        model_path = inputs / model_source.name
        reflections_path = inputs / reflections_source.name
        shutil.copy2(model_source, model_path)
        shutil.copy2(reflections_source, reflections_path)
        document = gemmi.cif.read(str(model_path))
        block = document.sole_block()
        methods = [gemmi.cif.as_string(value) for value in block.find_values("_exptl.method")]
        if "X-RAY DIFFRACTION" not in methods:
            raise ValueError("This workflow supports deposited X-ray diffraction models only.")
        structure = gemmi.read_structure(str(model_path))
        if len(structure) != 1 or structure[0].count_atom_sites() == 0:
            raise ValueError("Expected a nonempty, single-model deposited structure.")
        if site_path:
            site_position(structure, site_path)
        mtz_path = inputs / f"{pdb_id}-sf.mtz"
        mtz = convert_reflections(reflections_path, mtz_path)
        labels, warnings = check_observation_columns(mtz, prefer_intensity)
        model_spacegroup = gemmi.find_spacegroup_by_name(structure.spacegroup_hm)
        if model_spacegroup != mtz.spacegroup or not structure.cell.is_similar(mtz.cell, 0.01, 0.2):
            raise ValueError("Model/reflection cell or symmetry mismatch; inspect inputs manually.")
        command = [sys.executable, "-m", "servalcat", "refine_xtal_norefmac", "-s", "xray",
                   "--model", str(model_path), "--hklin", str(mtz_path), "--ncycle", str(ncycle)]
        if prefer_intensity:
            command.append("--prefer_intensity")
        command += ["--adp", "aniso", "--hydrogen", "all", "--hout", "-o", str(run / "refined")]
        import servalcat

        status.update({"command": command, "selected_columns": labels, "warnings": warnings,
                       "servalcat_version": servalcat.__version__, "gemmi_version": gemmi.__version__,
                       "python_version": sys.version, "monomer_library": os.environ.get("CLIBD_MON"),
                       "input_sha256": {path.name: file_sha256(path)
                                        for path in (model_path, reflections_path, mtz_path)},
                       "resolution_angstrom": mtz.resolution_high(),
                       "original_model": str(model_path), "reflections": str(mtz_path)})
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        with (run / "servalcat_output.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=run, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout)
        model_output, map_output = validate_refined_outputs(run)
        status.update({"status": "ready", "refined_model": str(model_output), "map_mtz": str(map_output),
                       "refinement_statistics": str(run / "refined_stats.json")})
        if site_path:
            status["site_position"] = site_position(gemmi.read_structure(str(model_output)), site_path)
        return status
    except Exception as error:
        status.update({"status": "failed", "error": str(error)})
        raise
    finally:
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
