"""E1 with the z-score baseline: python -m rcaeval_bench.run_zscore"""

from pathlib import Path

import numpy as np
import pandas as pd

from rcaeval_bench.evaluation import (
    FIXED_SIGMA,
    evaluate,
    fit_threshold,
    pre_injection_peaks,
    zscore_scores,
)
from rcaeval_bench.features import WINDOWS, table_path
from rcaeval_bench.preprocess import CLIP, SENSITIVITY_CLIPS

FEATURES = Path("data/features")
RESULTS = Path("results")


def summarize(metrics: list[dict], outcomes: pd.DataFrame) -> dict:
    mean = pd.DataFrame(metrics).mean()
    status = outcomes["status"].value_counts()
    return {
        "f1": mean["f1"],
        "f1_std": pd.DataFrame(metrics)["f1"].std(),
        "precision": mean["precision"],
        "recall": mean["recall"],
        "fpr": mean["false_positive_rate"],
        "detected": int(status.get("detected", 0)),
        "missed": int(status.get("missed", 0)),
        "pre_alarm": int(status.get("pre_alarm", 0)),
        "median_delay": outcomes["delay"].median(),
    }


def cross_validate(table: pd.DataFrame, rule: str) -> tuple[dict, pd.DataFrame]:
    """Test each repetition fold at a threshold taken from the other four."""
    scores = zscore_scores(table)
    metrics, outcomes, thresholds = [], [], []
    for fold in sorted(table["repetition"].unique()):
        test = table["repetition"] == fold
        threshold = (
            fit_threshold(pre_injection_peaks(table[~test], scores[~test]))
            if rule == "calibrated"
            else FIXED_SIGMA
        )
        fold_metrics, fold_outcomes = evaluate(table[test], scores[test], threshold)
        metrics.append(fold_metrics)
        outcomes += [{**o, "fold": fold, "threshold": threshold} for o in fold_outcomes]
        thresholds.append(threshold)

    outcomes = pd.DataFrame(outcomes)
    outcomes["delay"] = outcomes["delay"].astype("float64")
    return {"threshold": np.mean(thresholds), **summarize(metrics, outcomes)}, outcomes


def main() -> None:
    rows, per_case = [], []
    for clip in (CLIP, *SENSITIVITY_CLIPS):
        for window in WINDOWS:
            features = pd.read_parquet(table_path(FEATURES, window, clip))
            for system, table in features.groupby("system", sort=False):
                for rule in ("calibrated", "fixed_3sigma"):
                    key = {"clip": int(clip), "system": system, "window": window, "rule": rule}
                    summary, outcomes = cross_validate(table.reset_index(drop=True), rule)
                    rows.append({**key, **summary})
                    per_case.append(outcomes.assign(**key))

    RESULTS.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "e1_zscore.csv", index=False)
    pd.concat(per_case).to_csv(RESULTS / "e1_zscore_cases.csv", index=False)
    primary = summary[summary["rule"] == "calibrated"].drop(columns="rule")
    print(primary.sort_values(["window", "system", "clip"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
