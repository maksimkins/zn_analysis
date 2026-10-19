"""Load with Coot's Calculate > Run Script, then use its Python console:

review_refined_site("2pve", "/1/A/301/ZN")
review_refined_site("9y2e", ncycle=5, prefer_intensity=False)

Each call creates a new run; it does not assign labels or change startup settings.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

PROJECT_DIRECTORY = Path(r"C:\Users\Maxim\Desktop\zn_analysis")
SERVALCAT_PYTHON = Path(r"C:\Users\Maxim\anaconda3\envs\biology\python.exe")
COOT_MONOMER_LIBRARY = Path(r"C:\WinCoot\share\coot\lib\data\monomers")


def refinement_environment() -> dict[str, str]:
    environment = os.environ.copy()
    # WinCoot sets PYTHONHOME to its own Python; do not leak it into conda.
    for name in ("PYTHONHOME", "PYTHONPATH"):
        environment.pop(name, None)
    prefix = SERVALCAT_PYTHON.parent
    environment["PATH"] = os.pathsep.join(
        [str(prefix), str(prefix / "Library" / "bin"), str(prefix / "Scripts"),
         environment.get("PATH", "")])
    if not environment.get("CLIBD_MON") and COOT_MONOMER_LIBRARY.is_dir():
        environment["CLIBD_MON"] = str(COOT_MONOMER_LIBRARY)
    return environment


def open_refined_review(run_directory: str | Path) -> list[int]:
    """Load a successful run and hide older views without closing their data."""
    import coot

    run = Path(run_directory)
    with (run / "review.json").open(encoding="utf-8") as source:
        result = json.load(source)
    if result["status"] != "ready":
        raise ValueError(f"Review is not ready: {result.get('error', result['status'])}")
    for warning in result.get("warnings", []):
        print(f"WARNING: {warning}")
    previous_molecules = range(coot.graphics_n_molecules())
    loaded = []
    try:
        model = coot.handle_read_draw_molecule(result["refined_model"])
        if model < 0:
            raise RuntimeError("Coot could not load the refined model.")
        loaded.append(model)
        for amplitude, phase, difference in (("FWT", "PHWT", 0), ("DELFWT", "PHDELWT", 1)):
            imap = coot.make_and_draw_map(result["map_mtz"], amplitude, phase, "", 0, difference)
            if imap < 0:
                raise RuntimeError(f"Coot could not load {amplitude}/{phase}.")
            loaded.append(imap)
            coot.set_molecule_name(imap, f"{result['pdb_id'].upper()} re-refined {amplitude} | {run.name}")
        coot.set_molecule_name(model, f"{result['pdb_id'].upper()} re-refined model | {run.name}")
        if "site_position" in result:
            coot.set_rotation_centre(*result["site_position"])
    except Exception:
        for molecule in reversed(loaded):
            coot.close_molecule(molecule)
        raise
    # Avoid accidentally reviewing a mixture of old coordinates and new maps.
    for molecule in previous_molecules:
        if coot.is_valid_map_molecule(molecule) == 1:
            coot.set_map_displayed(molecule, 0)
        elif coot.is_valid_model_molecule(molecule) == 1:
            coot.set_mol_displayed(molecule, 0)
    return loaded


def review_refined_site(pdb_id: str, site_path: str | None = None, ncycle: int = 10,
                        prefer_intensity: bool = True) -> str:
    """Fetch, run the supplied anisotropic protocol, then open matching outputs."""
    import coot
    from gi.repository import GLib

    pdb_id = pdb_id.lower()
    if not re.fullmatch(r"[0-9][a-z0-9]{3}", pdb_id):
        raise ValueError("Expected a four-character PDB accession.")
    if isinstance(ncycle, bool) or not isinstance(ncycle, int) or ncycle < 1:
        raise ValueError("ncycle must be a positive integer.")
    if not SERVALCAT_PYTHON.is_file():
        raise FileNotFoundError(f"Set SERVALCAT_PYTHON in this script: {SERVALCAT_PYTHON}")
    output = PROJECT_DIRECTORY / "data" / "results" / "coot_review" / pdb_id
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run_", dir=output))
    arguments = {"pdb_id": pdb_id, "site_path": site_path, "ncycle": ncycle,
                 "prefer_intensity": prefer_intensity, "project_directory": str(PROJECT_DIRECTORY),
                 "run_directory": str(run)}
    (run / "request.json").write_text(json.dumps(arguments, indent=2), encoding="utf-8")
    worker = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from density.xray_refinement import run_refined_review; "
        "run_refined_review(**json.loads(sys.argv[2]))"
    )
    log = (run / "worker.log").open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            [str(SERVALCAT_PYTHON), "-u", "-c", worker, str(PROJECT_DIRECTORY / "src"),
             json.dumps(arguments)], cwd=PROJECT_DIRECTORY, env=refinement_environment(),
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    finally:
        log.close()

    def check_finished() -> bool:
        if process.poll() is None:
            return True
        if process.returncode != 0:
            message = f"Re-refinement failed. Inspect {run / 'worker.log'} and servalcat_output.log."
            print(message)
            coot.info_dialog(message)
            return False
        try:
            open_refined_review(run)
            coot.add_status_bar_text(f"Opened re-refined {pdb_id.upper()}; results: {run}")
            print(f"Re-refined model and maps opened: {run}")
        except Exception as error:
            coot.info_dialog(f"Could not open re-refinement outputs: {error}\nResults: {run}")
        return False

    try:
        GLib.timeout_add(500, check_finished)
    except Exception:
        # Do not leave an unmonitored refinement running if GUI scheduling fails.
        process.terminate()
        raise
    coot.add_status_bar_text(f"Preparing/re-refining {pdb_id.upper()} in background")
    print(f"Results: {run}\nThis refines the model, not only the maps; no labels are assigned.")
    return str(run)
