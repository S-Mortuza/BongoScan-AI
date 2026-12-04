"""Pre-registered, result-driven evidence gate for the project's main claim."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from .result_validation import REQUIRED_NOISES, REQUIRED_SEVERITIES, validate_full_result_bundle
from .runtime_state import utc_now, write_json_atomic

DEFAULT_MAX_CLEAN_MAP50_DROP = 0.03
DEFAULT_MINIMUM_NOISY_CONDITION_WINS = 11


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _degradation(clean_map50: float, noisy_map50: float) -> float:
    return 100.0 * (clean_map50 - noisy_map50) / max(clean_map50, 1e-12)


def build_claim_evidence(
    metric_rows: list[dict[str, Any]],
    per_class_rows: list[dict[str, Any]],
    max_clean_map50_drop: float = DEFAULT_MAX_CLEAN_MAP50_DROP,
    minimum_noisy_condition_wins: int = DEFAULT_MINIMUM_NOISY_CONDITION_WINS,
) -> dict[str, Any]:
    """Evaluate the E3-vs-E2 claim only after the strict FULL bundle is complete."""

    valid, reason = validate_full_result_bundle(metric_rows, per_class_rows)
    if not valid:
        raise ValueError(f"Claim evidence requires a valid FULL result bundle: {reason}")
    if not 0.0 <= max_clean_map50_drop <= 1.0:
        raise ValueError("max_clean_map50_drop must be between zero and one")
    total_conditions = len(REQUIRED_NOISES) * len(REQUIRED_SEVERITIES)
    if not 1 <= minimum_noisy_condition_wins <= total_conditions:
        raise ValueError("minimum_noisy_condition_wins is outside the valid condition count")

    indexed = {
        (
            str(row["model_id"]).strip(),
            str(row["noise_type"]).strip().lower(),
            str(row["severity"]).strip().lower(),
        ): row
        for row in metric_rows
    }
    clean = {
        model: float(indexed[(model, "clean", "clean")]["map50"])
        for model in ("E2", "E3")
    }
    noisy_map50: dict[str, list[float]] = {"E2": [], "E3": []}
    noisy_degradation: dict[str, list[float]] = {"E2": [], "E3": []}
    family_values: dict[str, dict[str, list[float]]] = {
        noise: defaultdict(list) for noise in REQUIRED_NOISES
    }
    condition_rows: list[dict[str, Any]] = []
    e3_map50_wins = 0
    e3_lower_degradation_wins = 0

    for noise in REQUIRED_NOISES:
        for severity in REQUIRED_SEVERITIES:
            e2_map50 = float(indexed[("E2", noise, severity)]["map50"])
            e3_map50 = float(indexed[("E3", noise, severity)]["map50"])
            e2_drop = _degradation(clean["E2"], e2_map50)
            e3_drop = _degradation(clean["E3"], e3_map50)
            noisy_map50["E2"].append(e2_map50)
            noisy_map50["E3"].append(e3_map50)
            noisy_degradation["E2"].append(e2_drop)
            noisy_degradation["E3"].append(e3_drop)
            family_values[noise]["E2"].append(e2_map50)
            family_values[noise]["E3"].append(e3_map50)
            if e3_map50 > e2_map50:
                e3_map50_wins += 1
            if e3_drop < e2_drop:
                e3_lower_degradation_wins += 1
            condition_rows.append(
                {
                    "noise_type": noise,
                    "severity": severity,
                    "e2_map50": round(e2_map50, 6),
                    "e3_map50": round(e3_map50, 6),
                    "e3_minus_e2_map50": round(e3_map50 - e2_map50, 6),
                    "e2_degradation_percent": round(e2_drop, 4),
                    "e3_degradation_percent": round(e3_drop, 4),
                }
            )

    mean_noisy = {model: fmean(values) for model, values in noisy_map50.items()}
    mean_degradation = {
        model: fmean(values) for model, values in noisy_degradation.items()
    }
    clean_drop = max(clean["E2"] - clean["E3"], 0.0)
    criteria = {
        "e3_mean_noisy_map50_higher_than_e2": mean_noisy["E3"] > mean_noisy["E2"],
        "e3_mean_degradation_lower_than_e2": (
            mean_degradation["E3"] < mean_degradation["E2"]
        ),
        "e3_wins_majority_of_noisy_conditions": (
            e3_map50_wins >= minimum_noisy_condition_wins
        ),
        "clean_map50_drop_within_pre_registered_limit": (
            clean_drop <= max_clean_map50_drop
        ),
    }
    supported = all(criteria.values())
    family_summary = [
        {
            "noise_type": noise,
            "e2_mean_map50": round(fmean(family_values[noise]["E2"]), 6),
            "e3_mean_map50": round(fmean(family_values[noise]["E3"]), 6),
            "e3_minus_e2_mean_map50": round(
                fmean(family_values[noise]["E3"]) - fmean(family_values[noise]["E2"]),
                6,
            ),
        }
        for noise in REQUIRED_NOISES
    ]
    return {
        "status": "passed",
        "claim_scope": "controlled synthetic mobile-corruption robustness on held-out BaDLAD test data",
        "claim": (
            "E3 is more robust than E2 under the controlled noisy benchmark without "
            "an unacceptable clean-test mAP@0.5 loss."
        ),
        "verdict": "supported" if supported else "not_supported",
        "criteria": criteria,
        "pre_registered_thresholds": {
            "maximum_clean_map50_drop": max_clean_map50_drop,
            "minimum_e3_noisy_condition_wins": minimum_noisy_condition_wins,
            "total_noisy_conditions": total_conditions,
        },
        "summary": {
            "e2_clean_map50": round(clean["E2"], 6),
            "e3_clean_map50": round(clean["E3"], 6),
            "clean_map50_drop_e2_to_e3": round(clean_drop, 6),
            "e2_mean_noisy_map50": round(mean_noisy["E2"], 6),
            "e3_mean_noisy_map50": round(mean_noisy["E3"], 6),
            "e3_mean_noisy_map50_gain": round(mean_noisy["E3"] - mean_noisy["E2"], 6),
            "e2_mean_degradation_percent": round(mean_degradation["E2"], 4),
            "e3_mean_degradation_percent": round(mean_degradation["E3"], 4),
            "degradation_reduction_percentage_points": round(
                mean_degradation["E2"] - mean_degradation["E3"], 4
            ),
            "e3_map50_condition_wins": e3_map50_wins,
            "e3_lower_degradation_condition_wins": e3_lower_degradation_wins,
        },
        "noise_family_summary": family_summary,
        "condition_evidence": condition_rows,
        "limitations": [
            "This verdict covers controlled synthetic corruption, not every real phone-camera condition.",
            "A paper-level claim should add an independently annotated real-mobile test set and uncertainty analysis.",
            "The detector finds layout regions; it does not classify noise or perform Bengali OCR.",
        ],
        "generated_utc": utc_now(),
    }


def _write_claim_plot(evidence: dict[str, Any], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    summary = evidence["summary"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    models = ["E2", "E3"]
    clean = [summary["e2_clean_map50"], summary["e3_clean_map50"]]
    noisy = [summary["e2_mean_noisy_map50"], summary["e3_mean_noisy_map50"]]
    positions = [0, 1]
    width = 0.34
    axes[0].bar([value - width / 2 for value in positions], clean, width, label="Clean")
    axes[0].bar([value + width / 2 for value in positions], noisy, width, label="Mean noisy")
    axes[0].set_xticks(positions, models)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("mAP@0.5")
    axes[0].set_title("E2 vs E3 accuracy")
    axes[0].legend()

    degradation = [
        summary["e2_mean_degradation_percent"],
        summary["e3_mean_degradation_percent"],
    ]
    bars = axes[1].bar(models, degradation, color=["#E16B3B", "#2D6CDF"])
    axes[1].set_ylabel("Mean degradation (%) — lower is better")
    axes[1].set_title("Controlled mobile-noise robustness")
    for bar, value in zip(bars, degradation, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1f}%",
            ha="center",
            va="bottom",
        )
    verdict = str(evidence["verdict"]).replace("_", " ").upper()
    figure.suptitle(f"Pre-registered claim verdict: {verdict}", fontweight="bold")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def write_claim_evidence(
    metrics_csv: str | Path,
    per_class_csv: str | Path,
    output_json: str | Path,
    output_plot: str | Path,
    max_clean_map50_drop: float = DEFAULT_MAX_CLEAN_MAP50_DROP,
    minimum_noisy_condition_wins: int = DEFAULT_MINIMUM_NOISY_CONDITION_WINS,
) -> dict[str, Any]:
    metrics = _read_csv(Path(metrics_csv))
    classes = _read_csv(Path(per_class_csv))
    evidence = build_claim_evidence(
        metrics,
        classes,
        max_clean_map50_drop=max_clean_map50_drop,
        minimum_noisy_condition_wins=minimum_noisy_condition_wins,
    )
    write_json_atomic(output_json, evidence)
    _write_claim_plot(evidence, Path(output_plot))
    return evidence
