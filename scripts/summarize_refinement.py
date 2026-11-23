"""Summarize the latest saved refinement attempt for each requested PDB."""

import csv
import json
from pathlib import Path
import sys
from typing import Any

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from density.refinement.xray_refinement import validate_refined_outputs, zinc_site_positions
from density.refinement.refinement_paths import refinement_storage
from density.refinement.review import write_json


def write_site_lists(project: Path, reviews: dict[str, Any]) -> None:
    output = project / "data/results/coot_review/summary"
    search = project / "data/results/zn_candidate_search"
    groups: dict[str, dict[str, Any]] = {"site_reviews": reviews}
    seen = set()
    for availability in ("available", "unavailable", "unknown"):
        name = f"sites_anomalous_{availability}"
        groups[name] = group = {}
        with (search / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                pdb_id = row["pdb_id"].strip().lower()
                site_path = row["site_path"].strip()
                if (pdb_id, site_path) in seen:
                    raise ValueError(f"Duplicate availability entry: {pdb_id} {site_path}")
                seen.add((pdb_id, site_path))
                entry = reviews[pdb_id]
                group.setdefault(pdb_id, {**entry, "sites": {}})["sites"][site_path] = entry["sites"][site_path]
    for name, group in groups.items():
        write_json(output / f"{name}.json", group)


def read_latest_run(directory: Path) -> tuple[dict[str, Any], Path | None]:
    if not directory.exists():
        return {}, None
    records = [child / "review.json" for child in directory.iterdir()
               if child.is_dir() and (child / "review.json").is_file()]
    if not records:
        return {}, None
    latest = max(records, key=lambda path: path.stat().st_mtime_ns)
    return json.loads(latest.read_text(encoding="utf-8")), latest


def summarize_refinement(project: Path = ROOT) -> None:
    directory = refinement_storage() / "coot_review"
    reviews = json.loads((directory / "site_reviews.json").read_text(encoding="utf-8"))
    rows = []
    for pdb_id, entry in tqdm(reviews.items(), desc="Checking refinements", unit="PDB"):
        record: dict[str, Any] = {}
        record_path = None
        available_sites: dict[str, list[float]] = {}
        problem = None
        try:
            record, record_path = read_latest_run(directory / pdb_id)
            state = record.get("status")
            outcome = {"ready": "Completed", "failed": "Failed", "interrupted": "Interrupted",
                       "running": "In progress or stopped without checkpoint",
                       "queued": "Not attempted"}.get(state, "Unknown run state")
            if record_path is None:
                outcome = "No run record"
            elif state == "ready":
                artifacts = Path(record.get("artifact_directory") or record_path.parent)
                model, _ = validate_refined_outputs(artifacts)
                available_sites = zinc_site_positions(gemmi.read_structure(str(model)))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            outcome = "Unreadable record or invalid outputs"
            problem = str(error)
        diagnostics = entry.get("refinement", {})
        for site_path in entry.get("sites", {}):
            refined = outcome == "Completed" and site_path in available_sites
            rows.append({
                "pdb_id": pdb_id,
                "site_path": site_path,
                "resolution_angstrom": entry.get("resolution_angstrom"),
                "run_outcome": outcome,
                "site_refined": refined,
                "site_issue": ("Target Zn absent or ambiguous in refined model"
                               if outcome == "Completed" and not refined else problem),
                "error": record.get("error", diagnostics.get("error")),
                "warnings": " | ".join(record.get("warnings", diagnostics.get("warnings", []))),
                "r_statistic": record.get("r_statistic", diagnostics.get("r_statistic")),
                **{f"{metric}_{stage}": record.get(metric, entry.get(metric, {})).get(stage)
                   for metric in ("rwork", "rfree") for stage in ("before", "after")},
                "run_record": str(record_path) if record_path else None,
            })
    if not rows:
        raise ValueError("No requested sites found in site_reviews.json.")
    sites = pd.DataFrame(rows)
    summary = sites.groupby("run_outcome", sort=True).agg(
        pdbs=("pdb_id", "nunique"), sites=("site_path", "size"),
        refined_sites=("site_refined", "sum")).reset_index()
    summary["not_refined_sites"] = summary["sites"] - summary["refined_sites"]
    total = {"run_outcome": "Total", "pdbs": sites["pdb_id"].nunique(),
             "sites": len(sites), "refined_sites": int(sites["site_refined"].sum()),
             "not_refined_sites": int((~sites["site_refined"]).sum())}
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
    output = project / "data/results/coot_review/summary"
    write_site_lists(project, reviews)
    output.mkdir(parents=True, exist_ok=True)
    sites.to_csv(output / "refinement_sites.csv", index=False)
    summary.to_csv(output / "refinement_summary.csv", index=False)

    completed = sites.loc[sites["run_outcome"] == "Completed", "pdb_id"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    maximum = max(total["pdbs"], total["sites"])
    for axis, title, labels, values in (
        (axes[0], "PDB refinement runs", ["Completed", "Not completed"],
         [completed, total["pdbs"] - completed]),
        (axes[1], "Requested Zn sites", ["Refined", "Not confirmed refined"],
         [total["refined_sites"], total["not_refined_sites"]]),
    ):
        bars = axis.bar(labels, values, color=["steelblue", "darkorange"])
        axis.bar_label(bars, padding=3)
        axis.set_title(title)
        axis.set_ylim(0, max(1, maximum * 1.15))
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Count (shared absolute scale)")
    fig.suptitle("Latest recorded attempt per PDB; completion is not a Zn correctness label")
    fig.tight_layout()
    fig.savefig(output / "refinement_counts.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(summary.to_string(index=False))
    print(f"Saved tables and chart: {output}")


if __name__ == "__main__":
    summarize_refinement()
