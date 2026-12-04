"""Validate the bundled DEMO CSVs and recompute the README summary."""
from pathlib import Path
from statistics import fmean
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from src.result_validation import validate_demo_result_bundle

def summarize():
    with (ROOT / "results/demo/metrics_demo_clean_noisy.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "results/demo/per_class_ap_demo.csv").open(newline="") as f:
        classes = list(csv.DictReader(f))
    valid, reason = validate_demo_result_bundle(rows, classes)
    if not valid:
        raise ValueError(reason)
    summary = {}
    for model in ("E1", "E2", "E3"):
        clean = next(r for r in rows if r["model_id"] == model and r["noise_type"] == "clean")
        noisy = [r for r in rows if r["model_id"] == model and r["noise_type"] != "clean"]
        summary[model] = {
            "clean_map50": float(clean["map50"]),
            "clean_map50_95": float(clean["map50_95"]),
            "mean_noisy_map50": fmean(float(r["map50"]) for r in noisy),
            "mean_degradation_percent": fmean(float(r["degradation_percent"]) for r in noisy),
            "checkpoint_sha256": clean["checkpoint_sha256"],
        }
    indexed = {(r["model_id"], r["noise_type"], r["severity"]): r for r in rows}
    wins = sum(float(r["map50"]) > float(indexed[("E2", r["noise_type"], r["severity"])]["map50"])
               for r in rows if r["model_id"] == "E3" and r["noise_type"] != "clean")
    criteria = {
        "higher_mean_noisy_map50": summary["E3"]["mean_noisy_map50"] > summary["E2"]["mean_noisy_map50"],
        "lower_mean_degradation": summary["E3"]["mean_degradation_percent"] < summary["E2"]["mean_degradation_percent"],
        "at_least_11_of_21_condition_wins": wins >= 11,
        "clean_map50_drop_at_most_0_03": summary["E2"]["clean_map50"] - summary["E3"]["clean_map50"] <= 0.03,
    }
    return {"run_mode":"DEMO", "publication_eligible":False,
            "aggregate_rows":len(rows), "per_class_rows":len(classes),
            "models":summary, "e3_noisy_condition_wins":wins,
            "criteria_recomputed_for_demo":criteria,
            "demo_claim_verdict":"supported" if all(criteria.values()) else "not_supported"}

if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
