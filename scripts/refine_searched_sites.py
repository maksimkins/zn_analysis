"""Refine searched X-ray PDBs before inspection; no Coot session is required."""

import csv
import json
import math
import os
from pathlib import Path
import re
import sys
from itertools import count
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from density.refinement.review import update_site_reviews, write_json
from density.refinement.refinement_paths import refinement_storage
from density.refinement.xray_refinement import run_refined_review

NCYCLE = 5
PREFER_INTENSITY = True
TIMEOUT = 3600
COOT_MONOMER_LIBRARY = Path(r"C:\WinCoot\share\coot\lib\data\monomers")


def read_searched_sites(directory: Path) -> dict[str, dict[str, Any]]:
    sites: dict[str, set[str]] = {}
    resolutions: dict[str, float | None] = {}
    for availability in ("available", "unavailable", "unknown"):
        path = directory / f"sites_anomalous_{availability}.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            if not {"pdb_id", "site_path"}.issubset(rows.fieldnames or []):
                raise ValueError(f"Missing pdb_id/site_path columns: {path}")
            for row in rows:
                pdb_id = row["pdb_id"].strip().lower()
                site_path = row["site_path"].strip()
                if (not re.fullmatch(r"[0-9][a-z0-9]{3}", pdb_id)
                        or not re.fullmatch(r"/[^/]+/[^/]+/[^/]+/[^/]+", site_path)):
                    raise ValueError(f"Invalid PDB/site path in {path}: {pdb_id} {site_path}")
                if row.get("group", "Searched unreviewed sites") != "Searched unreviewed sites":
                    raise ValueError(f"Non-searched entry in {path}: {pdb_id} {site_path}")
                if row.get("experimental_method", "x-ray") != "x-ray":
                    raise ValueError(f"Non-X-ray entry in {path}: {pdb_id} {site_path}")
                sites.setdefault(pdb_id, set()).add(site_path)
                try:
                    resolution = float(row.get("resolution_angstrom", ""))
                except (TypeError, ValueError):
                    resolution = None
                if resolution is not None and (not math.isfinite(resolution) or resolution <= 0):
                    resolution = None
                if pdb_id not in resolutions or resolutions[pdb_id] is None:
                    resolutions[pdb_id] = resolution
    if not sites:
        raise ValueError("No searched sites found; run notebook 05 first.")
    return {pdb_id: {"site_paths": sorted(paths), "resolution_angstrom": resolutions[pdb_id]}
            for pdb_id, paths in sorted(sites.items())}


def refine_searched_sites(project: Path = ROOT) -> int:
    """Save all requested sites, then checkpoint each sequential refinement."""
    sites = read_searched_sites(project / "data/results/zn_candidate_search")
    output = refinement_storage() / "coot_review"
    reviews_path = output / "site_reviews.json"
    previous_reviews = project / "data/results/coot_review/site_reviews.json"
    if previous_reviews.is_file() and not reviews_path.exists():
        write_json(reviews_path, json.loads(previous_reviews.read_text(encoding="utf-8")))
    library = os.environ.get("CLIBD_MON")
    if not library and COOT_MONOMER_LIBRARY.is_dir():
        os.environ["CLIBD_MON"] = str(COOT_MONOMER_LIBRARY)
    completed_sites = 0
    failures = 0
    for pdb_id, entry in sites.items():
        update_site_reviews(reviews_path, pdb_id, entry["resolution_angstrom"],
                            None, None, entry["site_paths"])
    print(f"Requested {len(sites)} PDBs / {sum(len(entry['site_paths']) for entry in sites.values())} searched Zn sites")
    print(f"Combined manual-review JSON: {reviews_path}")
    with tqdm(sites.items(), desc="Refining searched PDBs", unit="PDB") as progress:
        for pdb_id, entry in progress:
            site_paths = entry["site_paths"]
            progress.set_postfix_str(f"{pdb_id.upper()} | {len(site_paths)} sites")
            directory = output / pdb_id
            directory.mkdir(parents=True, exist_ok=True)
            for number in count(1):
                run = directory / f"run_{number}"
                try:
                    run.mkdir()
                except FileExistsError:
                    continue
                break
            try:
                result = run_refined_review(
                    pdb_id=pdb_id, project_directory=str(project), run_directory=str(run),
                    ncycle=NCYCLE, prefer_intensity=PREFER_INTENSITY, timeout=TIMEOUT,
                    site_paths=site_paths, reviews_path=str(reviews_path),
                )
            except KeyboardInterrupt:
                print(f"Stopped. Progress is saved in {reviews_path}")
                return 130
            if result["status"] != "ready":
                failures += 1
            else:
                matched = [path for path in site_paths
                           if "refined" in result["site_positions"].get(path, {})]
                completed_sites += len(matched)
                if len(matched) != len(site_paths):
                    failures += 1
    print(f"All requested sites saved; {completed_sites} have matched refined coordinates; {failures} PDBs need attention.")
    print(f"Review labels and notes manually in {reviews_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(refine_searched_sites())
