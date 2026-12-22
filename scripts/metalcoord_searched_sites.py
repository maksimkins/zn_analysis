"""Run MetalCoord Zn coordination statistics for the searched X-ray structures."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

from tqdm import tqdm

from refine_searched_sites import ROOT, read_searched_sites, refinement_storage
from density.refinement.review import write_json
from summarize_refinement import read_latest_run
from density.refinement.xray_refinement import validate_refined_outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb_ids", nargs="*", help="Optional subset of searched PDB IDs")
    parser.add_argument("--models", choices=("both", "deposited", "refined"), default="both")
    parser.add_argument("--resume", action="store_true", help="Skip completed reports for the selected model")
    args = parser.parse_args()
    sites = read_searched_sites(ROOT / "data/results/zn_candidate_search")
    if args.pdb_ids:
        wanted = set(pdb.lower() for pdb in args.pdb_ids)
        if missing := wanted - sites.keys():
            parser.error(f"Not in searched dataset: {', '.join(sorted(missing))}")
        sites = {pdb: entry for pdb, entry in sites.items() if pdb in wanted}
    executable = shutil.which("metalCoord", path=str(Path(sys.executable).parent)) or shutil.which("metalCoord")
    if executable is None:
        parser.error("metalCoord executable not found in the active environment")

    storage = refinement_storage()
    output = storage / "metalcoord"
    failed = False
    print(f"Analyzing {len(sites)} PDBs. Results: {output}", flush=True)
    variants = ("deposited", "refined") if args.models == "both" else (args.models,)
    jobs = [(variant, pdb, entry) for variant in variants for pdb, entry in sites.items()]
    progress = tqdm(jobs, desc="Running MetalCoord", unit="model")
    for variant, pdb, entry in progress:
        progress.set_postfix_str(f"{variant} | {pdb.upper()} | {len(entry['site_paths'])} sites")
        inputs = storage / "inputs" / pdb
        model = inputs / f"{pdb}.cif"
        pdb_model = inputs / f"{pdb}.pdb"
        if not model.is_file() and pdb_model.is_file():
            model = pdb_model
        pdb_output = output / variant / pdb
        pdb_output.mkdir(parents=True, exist_ok=True)
        report = pdb_output / f"{pdb}_zn.json"
        result = {"pdb_id": pdb, "searched_sites": entry["site_paths"], "model": str(model)}
        result["variant"] = variant
        try:
            if variant == "refined":
                record, record_path = read_latest_run(storage / "coot_review" / pdb)
                if record.get("status") != "ready" or record_path is None:
                    result.update(status="skipped", reason="No completed latest refinement")
                    write_json(pdb_output / "review.json", result)
                    continue
                model, _ = validate_refined_outputs(Path(record.get("artifact_directory") or record_path.parent))
                result["model"] = str(model)
                result["refinement_record"] = str(record_path)
            if args.resume and report.is_file() and (pdb_output / "review.json").is_file():
                previous = json.loads((pdb_output / "review.json").read_text(encoding="utf-8"))
                if previous.get("status") == "completed" and previous.get("model") == str(model):
                    continue
            if not model.is_file():
                raise FileNotFoundError(f"No deposited coordinate file in {inputs} for {pdb} (.cif or .pdb)")
            with tempfile.TemporaryDirectory(dir=pdb_output) as staging, (pdb_output / f"{pdb}.log").open("wb") as log:
                staged_report = Path(staging) / report.name
                subprocess.run(
                    [executable, "--no-progress", "stats", "-p", str(model),
                     "-l", "ZN", "-o", str(staged_report)],
                    stdout=log, stderr=subprocess.STDOUT, timeout=3600, check=True,
                )
                status = json.loads(Path(f"{staged_report}.status.json").read_text(encoding="utf-8"))
                if status["status"] != "Success":
                    raise ValueError(status.get("Reason", "MetalCoord reported failure"))
                json.loads(staged_report.read_text(encoding="utf-8"))
                for artifact in Path(staging).iterdir():
                    artifact.replace(pdb_output / artifact.name)
            result.update(status="completed", report=str(report))
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            failed = True
            result.update(status="failed", error=str(error))
        write_json(pdb_output / "review.json", result)
        if result["status"] == "failed":
            tqdm.write(f"{pdb.upper()}: failed. See {pdb_output / 'review.json'}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
