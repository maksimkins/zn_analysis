import hashlib
import gzip
from collections.abc import Callable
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
from urllib.error import HTTPError

import gemmi
import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from .review import read_refinement_r_values, save_refinement_checkpoint
from .refinement_paths import refinement_storage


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
                if url.lower().endswith(".gz"):
                    with gzip.GzipFile(fileobj=response) as uncompressed:
                        shutil.copyfileobj(uncompressed, output)
                else:
                    shutil.copyfileobj(response, output)
        if temporary_path.stat().st_size == 0:
            raise ValueError(f"Empty download: {url}")
        if not path.exists():
            temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def download_reflections(pdb_id: str, path: Path) -> str | None:
    """Reuse cached observations, then try RCSB and PDBe's listed reflection files."""
    cached = path.is_file()
    primary = f"https://files.rcsb.org/download/{pdb_id}-sf.cif"
    try:
        download_if_missing(primary, path)
        return None if cached else primary
    except HTTPError as error:
        if error.code not in (404, 410):
            raise
    api_url = f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/files/{pdb_id}"
    request = urllib.request.Request(api_url, headers={"User-Agent": "zn-analysis"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            files = json.load(response).get(pdb_id, {})
    except (OSError, ValueError) as error:
        raise RuntimeError(f"RCSB reflection file unavailable; could not check PDBe files: {error}") from error
    urls = list(dict.fromkeys(
        item["url"] for group in files.values() if isinstance(group, dict)
        for item in group.get("downloads", [])
        if item.get("label", "").lower().startswith("structure factor") and item.get("url")
    ))
    if not urls:
        raise RuntimeError(
            f"Experimental reflections unavailable for {pdb_id.upper()}: RCSB has no structure-factor file "
            "and PDBe lists no structure-factor download. Re-refinement cannot proceed; deposited data remain available."
        )
    failures = []
    for url in sorted(urls, key=lambda value: value.lower().endswith(".gz")):
        try:
            download_if_missing(url, path)
            return url
        except OSError as error:
            failures.append(f"{url}: {error}")
    raise RuntimeError("RCSB reflection file unavailable; PDBe downloads failed: " + "; ".join(failures))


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


def observed_reflections(mtz: gemmi.Mtz, labels: list[str]) -> NDArray[np.bool_]:
    observation_labels = labels[:-1] if len(labels) in (3, 5) else labels
    observed = np.zeros(mtz.nreflections, dtype=bool)
    for index in range(0, len(observation_labels), 2):
        values = mtz.column_with_label(observation_labels[index]).array
        sigmas = mtz.column_with_label(observation_labels[index + 1]).array
        observed |= np.isfinite(values) & np.isfinite(sigmas) & (sigmas > 0)
    return observed


def check_observation_columns(mtz: gemmi.Mtz, prefer_intensity: bool) -> tuple[list[str], list[str]]:
    from servalcat.xtal.sigmaa import decide_mtz_labels
    from servalcat.utils import logger

    # Prefer Friedel pairs explicitly; this also works without --prefer_anomalous.
    priority = ("K", "G", "J", "F") if prefer_intensity else ("G", "K", "F", "J")
    # Servalcat binds stdout when imported; never import it inside a temporary redirect.
    logger.stop()
    try:
        labels = list(decide_mtz_labels(mtz, require=priority, prefer_intensity=prefer_intensity))
    finally:
        logger.start()
    has_free = len(labels) in (3, 5)
    observed = observed_reflections(mtz, labels)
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


def write_refinement_free_flags(mtz: gemmi.Mtz, labels: list[str], path: Path) -> None:
    asu = gemmi.ReciprocalAsu(mtz.spacegroup)
    operations = mtz.spacegroup.operations()
    assignments: dict[tuple[int, int, int], int] = {}
    observed = observed_reflections(mtz, labels)
    flags = mtz.column_with_label(labels[-1]).array
    for indices, value in zip(mtz.make_miller_array()[observed], flags[observed]):
        canonical, _ = asu.to_asu([int(index) for index in indices], operations)
        key = tuple(canonical)
        flag = int(value)
        if key in assignments and assignments[key] != flag:
            raise ValueError("Conflicting deposited free flags for symmetry/Friedel-equivalent "
                             "reflections. Resolve explicitly; flags were not replaced.")
        assignments[key] = flag
    output = gemmi.Mtz(with_base=True)
    output.spacegroup = mtz.spacegroup
    output.set_cell_for_all(mtz.cell)
    output.add_dataset("deposited_free_flags")
    output.add_column("FREE", "I")
    output.set_data(np.asarray([(*key, flag) for key, flag in sorted(assignments.items())],
                               dtype=np.float32))
    output.write_to_file(str(path))


def refinement_quality_warnings(statistics: Path, log_path: Path) -> list[str]:
    rwork, rfree, metric = read_refinement_r_values(statistics)
    warnings = []
    if rfree["before"] is None or rfree["after"] is None:
        warnings.append("R-free comparison is unavailable; independent refinement validation is unavailable.")
    else:
        increase = rfree["after"] - rfree["before"]
        if increase > 0.01:
            warnings.append(f"{metric}free increased by {increase:.4f}; exceeds provisional "
                            "0.01 (1 percentage point) review threshold.")
        if rwork["after"] is not None and rfree["after"] - rwork["after"] > 0.08:
            warnings.append(f"Final {metric}free-{metric}work gap exceeds provisional 0.08 review threshold.")
        if rwork["before"] is not None and rwork["after"] is not None:
            gap_change = ((rfree["after"] - rwork["after"])
                          - (rfree["before"] - rwork["before"]))
            if gap_change > 0.01:
                warnings.append(f"{metric}free-{metric}work gap increased by {gap_change:.4f}; "
                                "exceeds provisional 0.01 review threshold.")
        cycles = json.loads(statistics.read_text(encoding="utf-8"))
        earlier = [cycle.get("data", {}).get("summary", {}).get(metric + "free")
                   for cycle in cycles if isinstance(cycle.get("Ncyc"), (int, float))
                   and cycle["Ncyc"] > 0]
        finite = [float(value) for value in earlier if isinstance(value, (int, float))
                  and np.isfinite(value)]
        if finite and rfree["after"] - min(finite) > 0.01:
            warnings.append(f"Final {metric}free deteriorated by more than 0.01 relative to an "
                            "earlier refined cycle; inspect the cycle trajectory.")
    log = log_path.read_text(encoding="utf-8", errors="replace")
    for marker, message in (
        ("function not minimised", "Optimizer reported 'function not minimised'"),
        ("-LL has increased after ML parameter optimization", "Likelihood worsened after ML parameter optimization"),
        ("Metal link will be added", "Automatic metal links were added; inspect metal-site restraints"),
    ):
        count = log.count(marker)
        if count:
            warnings.append(f"{message} ({count} log occurrences).")
    if "ad-hoc" in log.lower() or "unknown ligand" in log.lower():
        warnings.append("Log mentions unknown ligands/ad-hoc restraints; inspect ligand restraints.")
    return warnings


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


def zinc_site_positions(structure: gemmi.Structure) -> dict[str, list[float]]:
    paths = {f"/{model.num}/{chain.name}/{residue.seqid}/{atom.name.strip()}"
             for model in structure for chain in model for residue in chain for atom in residue
             if atom.element.name == "Zn"}
    positions = {}
    for path in sorted(paths):
        try:
            positions[path] = site_position(structure, path)
        except ValueError:
            # A path without altloc cannot uniquely identify alternate Zn atoms.
            continue
    return positions


def validate_map_coefficients(path: Path, structure: gemmi.Structure) -> gemmi.Mtz:
    mtz = gemmi.read_mtz_file(str(path))
    if (gemmi.find_spacegroup_by_name(structure.spacegroup_hm) != mtz.spacegroup
            or not structure.cell.is_similar(mtz.cell, 0.01, 0.2)):
        raise ValueError(f"Model/map cell or symmetry mismatch: {path}")
    for amplitude, phase in (("FWT", "PHWT"), ("DELFWT", "PHDELWT")):
        values = mtz.column_with_label(amplitude).array
        phases = mtz.column_with_label(phase).array
        if not (np.isfinite(values) & np.isfinite(phases)).any():
            raise ValueError(f"No finite coefficients for {amplitude}/{phase}: {path}")
    return mtz


def prepare_inputs(pdb_id: str, project: Path,
                   checkpoint: Callable[[dict[str, Any]], None] | None = None,
                   ) -> tuple[Path, Path, Path | None, gemmi.Structure]:
    cache = refinement_storage() / "inputs" / pdb_id
    legacy_cache = project / "pdbs/test" / pdb_id
    sources = [cache / f"{pdb_id}.cif", cache / f"{pdb_id}-sf.cif", cache / f"{pdb_id}_map.mtz"]
    for target in sources:
        old = legacy_cache / target.name
        if old.is_file() and old.stat().st_size and not target.exists():
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, target)
    urls = [f"https://files.rcsb.org/download/{pdb_id}.cif",
            f"https://files.rcsb.org/download/{pdb_id}-sf.cif",
            f"https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_id}_map.mtz"]
    download_if_missing(urls[0], sources[0])
    block = gemmi.cif.read(str(sources[0])).sole_block()
    methods = [gemmi.cif.as_string(value) for value in block.find_values("_exptl.method")]
    if "X-RAY DIFFRACTION" not in methods:
        raise ValueError("This workflow supports deposited X-ray diffraction models only.")
    structure = gemmi.read_structure(str(sources[0]))
    if len(structure) != 1 or structure[0].count_atom_sites() == 0:
        raise ValueError("Expected a nonempty, single-model deposited structure.")
    if checkpoint:
        checkpoint({"stage": "preparing_maps", "original_model": str(sources[0]),
                    "resolution_angstrom": structure.resolution if structure.resolution > 0 else None,
                    "site_positions": {path: {"deposited": position}
                                       for path, position in zinc_site_positions(structure).items()}})
    original_mtz = sources[2]
    try:
        download_if_missing(urls[2], original_mtz)
        validate_map_coefficients(original_mtz, structure)
    except Exception as error:
        original_mtz = None
        if checkpoint:
            checkpoint({"original_mtz": None, "warnings": [f"Deposited maps unavailable: {error}"]})
    if checkpoint:
        checkpoint({"stage": "preparing_reflections",
                    "original_mtz": str(original_mtz) if original_mtz else None})
    reflection_source = download_reflections(pdb_id, sources[1])
    if checkpoint:
        checkpoint({"reflection_source": reflection_source})
    if original_mtz is None:
        sources = sources[:2]
    source_hashes = {path.name: file_sha256(path) for path in sources}
    key = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:24]
    snapshot = cache / "coot_inputs" / key
    snapshot.mkdir(parents=True, exist_ok=True)
    for source in sources:
        target = snapshot / source.name
        if not target.exists():
            shutil.copy2(source, target)
        if file_sha256(target) != source_hashes[source.name]:
            raise ValueError(f"Preserved input was modified: {target}")
    mtz_path = snapshot / f"{pdb_id}-sf.mtz"
    if not mtz_path.exists():
        old_snapshot = legacy_cache / "coot_inputs" / key
        old_mtz = old_snapshot / mtz_path.name
        if old_mtz.is_file() and all(
            (old_snapshot / name).is_file() and file_sha256(old_snapshot / name) == digest
            for name, digest in source_hashes.items()
        ):
            shutil.copy2(old_mtz, mtz_path)
        else:
            convert_reflections(snapshot / sources[1].name, mtz_path)
    return (snapshot / sources[0].name, mtz_path,
            snapshot / original_mtz.name if original_mtz else None, structure)


def refinement_cache_key(paths: list[Path], labels: list[str], ncycle: int,
                          prefer_intensity: bool, structure: gemmi.Structure) -> str:
    import servalcat

    library = Path(os.environ.get("CLIBD_MON", "__missing_monomer_library__"))
    library_files = [library / "list" / "mon_lib_list.cif", library / "ener_lib.cif"]
    library_files += [library / name[0].lower() / f"{name}.cif"
                      for name in structure[0].get_all_residue_names() if name]
    identity = {"protocol": 3, "inputs": {str(path): file_sha256(path) for path in paths},
                "ncycle": ncycle, "prefer_intensity": prefer_intensity, "labels": labels,
                "servalcat": servalcat.__version__, "gemmi": gemmi.__version__,
                "python": sys.version, "monomer_library": str(library.resolve()),
                "restraints": {str(path): file_sha256(path) for path in library_files if path.is_file()}}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def find_cached_review(directory: Path, run: Path, key: str) -> dict[str, Any] | None:
    for path in sorted(directory.glob("*/review.json")):
        if path.parent == run:
            continue
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("status") != "ready" or result.get("cache_key") != key:
                continue
            if result.get("artifact_directory") != str(path.parent):
                continue
            if not all(Path(name).is_file() and file_sha256(Path(name)) == digest
                       for name, digest in result["output_sha256"].items()):
                continue
            validate_refined_outputs(path.parent)
            return result
        except (OSError, ValueError, KeyError, RuntimeError):
            continue
    return None


def validate_refined_outputs(run_directory: Path) -> tuple[Path, Path]:
    model_path = run_directory / "refined.mmcif"
    mtz_path = run_directory / "refined.mtz"
    structure = gemmi.read_structure(str(model_path))
    if len(structure) != 1 or structure[0].count_atom_sites() == 0:
        raise ValueError("Refinement did not produce a nonempty, single-model structure.")
    validate_map_coefficients(mtz_path, structure)
    with (run_directory / "refined_stats.json").open(encoding="utf-8") as source:
        if not json.load(source):
            raise ValueError("Empty refinement statistics.")
    return model_path, mtz_path


def run_refined_review(pdb_id: str, project_directory: str, run_directory: str,
                       site_path: str | None = None, ncycle: int = 5,
                       prefer_intensity: bool = True, timeout: int = 3600,
                       site_paths: list[str] | None = None,
                       reviews_path: str | None = None) -> dict[str, Any]:
    """Checkpoint each stage; return failed state while preserving usable files."""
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
    review_file = Path(reviews_path) if reviews_path else refinement_storage() / "coot_review/site_reviews.json"
    requested_sites = sorted(set(site_paths or ([site_path] if site_path else [])))
    cache = refinement_storage() / "inputs" / pdb_id
    status: dict[str, Any] = {
        "pdb_id": pdb_id, "site_path": site_path, "status": "running", "stage": "preparing_model",
        "error": None, "artifact_directory": str(run), "warnings": [],
        "original_model": str(cache / f"{pdb_id}.cif"),
        "original_mtz": str(cache / f"{pdb_id}_map.mtz"),
        "refined_model": str(run / "refined.mmcif"), "map_mtz": str(run / "refined.mtz"),
        "refinement_statistics": str(run / "refined_stats.json"),
        "site_reviews_json": str(review_file), "site_positions": {},
        "rwork": {"before": None, "after": None}, "rfree": {"before": None, "after": None},
    }
    # Exclusive creation rejects accidental reuse, including failed or partial runs.
    with status_path.open("x", encoding="utf-8") as output:
        json.dump(status, output, indent=2)

    def checkpoint(updates: dict[str, Any]) -> None:
        status.update(updates)
        paths = requested_sites or sorted(status.get("site_positions", {}))
        save_refinement_checkpoint(status_path, status, review_file, paths)

    lock_path = run.parent / f".{pdb_id}_refinement.lock"
    lock_owned = False
    progress = tqdm(total=5, desc=f"{pdb_id.upper()} refinement", unit="stage", mininterval=0)
    try:
        checkpoint({})
        progress.set_postfix_str("Preparing inputs")
        try:
            with lock_path.open("x", encoding="utf-8") as lock:
                lock.write(str(os.getpid()))
            lock_owned = True
        except FileExistsError:
            raise RuntimeError(f"Another preparation may be running. Inspect {lock_path}; "
                               "remove a stale lock only after confirming that job has stopped.") from None
        model_path, mtz_path, original_mtz, structure = prepare_inputs(pdb_id, project, checkpoint)
        checkpoint({"original_model": str(model_path),
                    "original_mtz": str(original_mtz) if original_mtz else None,
                    "reflections": str(mtz_path), "stage": "checking_observations"})
        progress.update(1)
        progress.set_postfix_str("Checking observations and cache")
        if site_path:
            site_position(structure, site_path)
        mtz = gemmi.read_mtz_file(str(mtz_path))
        with (run / "input_check.log").open("w", encoding="utf-8") as log:
            log.write("Available MTZ columns: " + ", ".join(mtz.column_labels()) + "\n")
            try:
                labels, warnings = check_observation_columns(mtz, prefer_intensity)
            except Exception as error:
                log.write(f"Column check failed: {error}\n")
                raise
            log.write("Selected columns: " + ", ".join(labels) + "\n")
            for warning in warnings:
                log.write(warning + "\n")
        status["warnings"].extend(warnings)
        spacings = mtz.make_d_array()
        measured = observed_reflections(mtz, labels) & np.isfinite(spacings) & (spacings > 0)
        if not measured.any():
            raise ValueError("No valid nonzero-index observations for a resolution estimate.")
        resolution = float(spacings[measured].min())
        model_spacegroup = gemmi.find_spacegroup_by_name(structure.spacegroup_hm)
        if model_spacegroup != mtz.spacegroup or not structure.cell.is_similar(mtz.cell, 0.01, 0.2):
            raise ValueError("Model/reflection cell or symmetry mismatch; inspect inputs manually.")
        inputs = [model_path, mtz_path] + ([original_mtz] if original_mtz else [])
        checkpoint({"resolution_angstrom": resolution, "selected_columns": labels, "stage": "checking_cache"})
        key = refinement_cache_key(inputs, labels, ncycle,
                                   prefer_intensity, structure)
        cached = find_cached_review(run.parent, run, key)
        progress.update(1)
        if cached:
            progress.total = 3
            progress.set_postfix_str("Reusing cached refinement; saving R-values")
            status.update(cached)
            rwork, rfree, metric = read_refinement_r_values(Path(status["refinement_statistics"]))
            checkpoint({"site_path": site_path,
                        "site_reviews_json": str(review_file), "status": "ready", "stage": "complete",
                        "error": None, "rwork": rwork, "rfree": rfree, "r_statistic": metric})
            return status
        adp = "aniso" if resolution <= 1.5 else "iso"
        observation_labels = labels
        free_path = None
        if len(labels) in (3, 5):
            free_path = run / "deposited_free_flags.mtz"
            write_refinement_free_flags(mtz, labels, free_path)
            observation_labels = labels[:-1]
        command = [sys.executable, "-m", "servalcat", "refine_xtal_norefmac", "-s", "xray",
                   "--model", str(model_path), "--hklin", str(mtz_path), "--ncycle", str(ncycle),
                   "--labin", ",".join(observation_labels)]
        if free_path is not None:
            command += ["--hklin_free", str(free_path), "--labin_free", "FREE"]
        if prefer_intensity:
            command.append("--prefer_intensity")
        command += ["--adp", adp, "--hydrogen", "all", "--hout", "--find_links",
                    "--newligand_continue", "--ncsr", "--jellybody", "-o", str(run / "refined")]
        import servalcat

        checkpoint({"command": command, "selected_columns": labels,
                       "cache_key": key, "artifact_directory": str(run),
                       "servalcat_version": servalcat.__version__, "gemmi_version": gemmi.__version__,
                       "python_version": sys.version, "monomer_library": os.environ.get("CLIBD_MON"),
                       "input_sha256": {str(path): file_sha256(path) for path in inputs},
                       "resolution_angstrom": resolution,
                       "original_model": str(model_path),
                       "original_mtz": str(original_mtz) if original_mtz else None,
                       "reflections": str(mtz_path), "stage": "refining"})
        original_positions = zinc_site_positions(structure)
        progress.set_postfix_str("Running Servalcat; details in servalcat_output.log")
        with (run / "servalcat_output.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=run, stdout=log, stderr=subprocess.STDOUT)
            try:
                returncode = process.wait(timeout=timeout)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)
        progress.update(1)
        progress.set_postfix_str("Validating outputs and reading R-values")
        checkpoint({"stage": "validating_outputs"})
        model_output, map_output = validate_refined_outputs(run)
        refined_positions = zinc_site_positions(gemmi.read_structure(str(model_output)))
        status["site_positions"] = {
            path: {"deposited": position, **({"refined": refined_positions[path]}
                                            if path in refined_positions else {})}
            for path, position in original_positions.items()}
        rwork, rfree, metric = read_refinement_r_values(run / "refined_stats.json")
        status.update({"r_statistic": metric, "rwork": rwork, "rfree": rfree})
        warnings = status["warnings"]
        missing = [path for path in requested_sites
                   if "refined" not in status["site_positions"].get(path, {})]
        if missing:
            warnings.append("Sites unavailable in refined coordinates: " + ", ".join(missing))
        quality_warnings = refinement_quality_warnings(run / "refined_stats.json",
                                                      run / "servalcat_output.log")
        warnings.extend(quality_warnings)
        status["quality"] = "needs_review" if warnings else "no_warning"
        progress.update(1)
        progress.set_postfix_str("Saving review statistics")
        checkpoint({"stage": "saving_statistics"})
        status.update({"status": "ready", "stage": "complete", "refined_model": str(model_output),
                       "map_mtz": str(map_output),
                       "refinement_statistics": str(run / "refined_stats.json"),
                       "output_sha256": {str(path): file_sha256(path) for path in
                                         (model_output, map_output, run / "refined_stats.json")}})
        return status
    except KeyboardInterrupt:
        status.update({"status": "interrupted", "error": "Stopped by user."})
        progress.set_postfix_str("Interrupted")
        raise
    except Exception as error:
        reason = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            log_path = run / "servalcat_output.log"
            if log_path.is_file():
                reason += "\n" + log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        status.update({"status": "failed", "error": reason})
        progress.set_postfix_str("Failed")
        return status
    finally:
        try:
            checkpoint({})
            if status["status"] == "ready":
                progress.set_postfix_str("Complete")
                progress.update(1)
        finally:
            try:
                progress.close()
            finally:
                if lock_owned:
                    lock_path.unlink(missing_ok=True)
