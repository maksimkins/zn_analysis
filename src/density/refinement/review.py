"""Read refinement statistics and initialize JSON fields for manual review."""

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".json.part")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(document, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_refinement_r_values(path: Path) -> tuple[dict[str, float | None], dict[str, float | None], str]:
    with path.open(encoding="utf-8") as source:
        cycles = json.load(source)
    before = next((cycle for cycle in cycles if cycle.get("Ncyc") == 0), {})
    final_cycles = [cycle for cycle in cycles if isinstance(cycle.get("Ncyc"), (int, float))
                    and cycle["Ncyc"] > 0]
    after = max(final_cycles, key=lambda cycle: cycle["Ncyc"], default={})
    summaries = {"before": before.get("data", {}).get("summary", {}),
                 "after": after.get("data", {}).get("summary", {})}
    metric = "R1" if any(any(key.startswith("R1") for key in summary)
                         for summary in summaries.values()) else "R"
    result = {}
    for suffix in ("work", "free"):
        result[suffix] = {}
        for stage, summary in summaries.items():
            value = summary.get(metric + suffix)
            result[suffix][stage] = (float(value) if isinstance(value, (int, float))
                                    and math.isfinite(value) else None)
    return result["work"], result["free"], metric


def update_site_reviews(path: Path, pdb_id: str, resolution: float | None,
                        rwork: dict[str, float | None] | None,
                        rfree: dict[str, float | None] | None, site_paths: list[str],
                        refinement: dict[str, Any] | None = None) -> None:
    original = path.read_text(encoding="utf-8") if path.exists() else None
    document = json.loads(original) if original is not None else {}
    entry = document.setdefault(pdb_id, {})
    entry.setdefault("resolution_angstrom", resolution)
    if resolution is not None:
        entry["resolution_angstrom"] = resolution
    for name, values in (("rwork", rwork), ("rfree", rfree)):
        if values is None:
            entry.setdefault(name, {"before": None, "after": None})
        else:
            entry[name] = values
    if refinement is not None:
        entry["refinement"] = {name: value for name, value in refinement.items()
                               if name not in ("status", "stage", "quality")}
    else:
        entry.setdefault("refinement", {"error": None, "warnings": [], "r_statistic": None})
    for name in ("status", "stage", "quality"):
        entry["refinement"].pop(name, None)
    sites = entry.setdefault("sites", {})
    for site_path in site_paths:
        site = sites.setdefault(site_path, {})
        site.setdefault("label", "unreviewed")
        site.setdefault("notes", "")
        site["coot_command"] = f"review_refined_site({pdb_id!r}, {site_path!r})"
    current = path.read_text(encoding="utf-8") if path.exists() else None
    if current != original:
        raise RuntimeError("Review JSON changed while updating; retry without overwriting manual edits.")
    if original is None or json.loads(original) != document:
        write_json(path, document)


def save_refinement_checkpoint(status_path: Path, status: dict[str, Any],
                               reviews_path: Path, site_paths: list[str]) -> None:
    """Save technical state and the combined review entry before the next stage."""
    status.pop("run_directory", None)
    write_json(status_path, status)
    refinement = {"error": status.get("error")}
    refinement["warnings"] = status.get("warnings", [])
    refinement["r_statistic"] = status.get("r_statistic")
    update_site_reviews(reviews_path, status["pdb_id"], status.get("resolution_angstrom"),
                        status.get("rwork"), status.get("rfree"), site_paths, refinement)
