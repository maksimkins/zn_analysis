"""Load in Coot, then call review_refined_site("2pve", "/1/A/301/ZN").

Refine beforehand with scripts/refine_searched_sites.py. This viewer opens all
available deposited/refined models and FWT/DELFWT maps, including partial runs.
Objects from the previous review are closed after replacement files are loaded.
Use Coot's Display Manager and edit review labels/notes manually in the JSON.
"""

import json
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_DIRECTORY = Path(r"C:\Users\Maxim\Desktop\zn_analysis")
sys.path.insert(0, str(PROJECT_DIRECTORY / "src"))
from density.refinement_paths import refinement_storage

_CURRENT_REVIEW = globals().get("_CURRENT_REVIEW", {})


def centre_on_site(site_path: str, result: dict[str, Any], models: dict[str, int]) -> bool:
    import coot

    positions = result.get("site_positions", {}).get(site_path, {})
    parts = site_path.strip("/").split("/")
    if len(parts) != 4:
        return False
    _, chain, sequence, atom_name = parts
    sequence_id = re.fullmatch(r"(-?\d+)([A-Za-z]?)", sequence)
    if sequence_id is None:
        return False
    for version in ("refined", "deposited"):
        if version not in models:
            continue
        if version in positions:
            coot.set_rotation_centre(*positions[version])
            return True
        try:
            atoms = coot.residue_info_py(models[version], chain, int(sequence_id[1]), sequence_id[2]) or []
        except Exception:
            continue
        matches = [atom for atom in atoms if atom[0][0].strip() == atom_name]
        if len(matches) == 1:
            coot.set_rotation_centre(*matches[0][2])
            return True
    for version in ("deposited", "refined"):
        if version in positions:
            coot.set_rotation_centre(*positions[version])
            return True
    return False


def open_refined_review(run_directory: str | Path, site_path: str | None = None) -> list[int]:
    """Open each usable object independently and report missing or unreadable data."""
    import coot

    run = Path(run_directory)
    status_path = run / "review.json"
    messages = []
    result: dict[str, Any] = {}
    if status_path.is_file():
        try:
            result = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            messages.append(f"Cannot read run information: {error}")
    pdb_id = result.get("pdb_id") or (run.name if re.fullmatch(r"[0-9][a-z0-9]{3}", run.name) else run.parent.name)
    cache = refinement_storage() / "inputs" / pdb_id
    legacy_cache = PROJECT_DIRECTORY / "pdbs/test" / pdb_id
    state = result.get("status", "not_run")
    selected_site = site_path if site_path is not None else result.get("site_path")
    models = {}
    maps = {}
    objects = {}
    previous = _CURRENT_REVIEW.get("objects", {})
    loaded = []

    for version, model_candidates, map_candidates, colour in (
        ("deposited", [result.get("original_model"), cache / f"{pdb_id}.cif",
                       legacy_cache / f"{pdb_id}.cif", legacy_cache / f"{pdb_id}.pdb",
                       PROJECT_DIRECTORY / "pdbs/all" / f"{pdb_id}.pdb"],
         [result.get("original_mtz"), cache / f"{pdb_id}_map.mtz",
          legacy_cache / f"{pdb_id}_map.mtz"], (0.35, 0.55, 1.0)),
        ("refined", [result.get("refined_model"), run / "refined.mmcif", run / "refined.pdb"],
         [result.get("map_mtz"), run / "refined.mtz"], (0.1, 0.8, 0.8)),
    ):
        suffix = f" [{state}]" if version == "refined" and state != "ready" else ""
        model_candidates = list(dict.fromkeys(Path(path) for path in model_candidates if path))
        for path in model_candidates:
            if not path.is_file():
                continue
            try:
                key = ("model", str(path), path.stat().st_mtime_ns)
                model = previous.get(key, -1)
                if model < 0 or coot.is_valid_model_molecule(model) != 1:
                    model = coot.handle_read_draw_molecule(str(path))
                if model < 0:
                    raise RuntimeError("Coot could not read this file")
                coot.set_molecule_name(model, f"{pdb_id.upper()} {version} model{suffix}")
                models[version] = model
                objects[key] = model
                loaded.append(model)
                break
            except Exception as error:
                messages.append(f"Cannot open {version} model {path.name}: {error}")
        if version not in models:
            messages.append(f"{version.capitalize()} model is unavailable.")

        map_candidates = list(dict.fromkeys(Path(path) for path in map_candidates if path))
        for amplitude, phase, difference in (("FWT", "PHWT", 0), ("DELFWT", "PHDELWT", 1)):
            for path in map_candidates:
                if not path.is_file():
                    continue
                try:
                    key = ("map", str(path), path.stat().st_mtime_ns, amplitude)
                    imap = previous.get(key, -1)
                    if imap < 0 or coot.is_valid_map_molecule(imap) != 1:
                        imap = coot.make_and_draw_map(str(path), amplitude, phase, "", 0, difference)
                    if imap < 0:
                        raise RuntimeError(f"Coot could not read {amplitude}/{phase}")
                    coot.set_molecule_name(imap, f"{pdb_id.upper()} {version} {amplitude}{suffix}")
                    if not difference:
                        coot.set_map_colour(imap, *colour)
                    maps[(version, amplitude)] = imap
                    objects[key] = imap
                    loaded.append(imap)
                    break
                except Exception as error:
                    messages.append(f"Cannot open {version} {amplitude} from {path.name}: {error}")
            if (version, amplitude) not in maps:
                messages.append(f"{version.capitalize()} {amplitude}/{phase} map is unavailable.")

    if "deposited" in models and "refined" in models:
        try:
            # Reapply crystal metadata inside Coot; display switches alone cannot restore it.
            success = coot.set_unit_cell_and_space_group_using_molecule(
                models["refined"], models["deposited"])
            if success != 1:
                messages.append("Coot could not assign deposited cell/symmetry to the refined model.")
        except Exception as error:
            messages.append(f"Cannot restore refined-model symmetry in Coot: {error}")
    if models:
        coot.set_show_symmetry_master(1)
        for model in models.values():
            coot.set_show_symmetry_molecule(model, 1)
    if selected_site and not centre_on_site(selected_site, result, models):
        messages.append(f"Cannot centre on {selected_site}; available objects are still displayed.")
    scrollable = maps.get(("refined", "FWT"), maps.get(("deposited", "FWT")))
    if scrollable is None and maps:
        scrollable = next(iter(maps.values()))
    if scrollable is not None:
        coot.set_scrollable_map(scrollable)
    if loaded:
        for key, molecule in previous.items():
            if molecule in loaded:
                continue
            try:
                if (coot.is_valid_model_molecule(molecule) == 1
                        or coot.is_valid_map_molecule(molecule) == 1):
                    coot.close_molecule(molecule)
            except Exception as error:
                objects[key] = molecule
                messages.append(f"Cannot close previous review object {molecule}: {error}")
        _CURRENT_REVIEW.clear()
        _CURRENT_REVIEW.update({"result": result, "site_path": selected_site, "objects": objects})
    else:
        messages.append("No replacement objects loaded; previous review remains open.")
    coot.add_status_bar_text(f"{pdb_id.upper()} | refinement: {state} | {len(loaded)} objects loaded")
    if state != "ready":
        messages.insert(0, f"Refinement status: {state}. Available files are displayed. Details: {status_path}")
    messages.extend(result.get("warnings", []))
    if messages:
        coot.info_dialog("\n".join(dict.fromkeys(messages)))
    return loaded


def review_refined_site(pdb_id: str, site_path: str | None = None) -> str:
    """Open the latest saved attempt, or cached deposited data if no attempt exists."""
    pdb_id = pdb_id.lower()
    if not re.fullmatch(r"[0-9][a-z0-9]{3}", pdb_id):
        raise ValueError("Expected a four-character PDB accession.")
    output = refinement_storage() / "coot_review" / pdb_id
    runs = list(output.glob("*/review.json"))
    run = max(runs, key=lambda path: path.stat().st_mtime_ns).parent if runs else refinement_storage() / "inputs" / pdb_id
    open_refined_review(run, site_path)
    return str(run)
