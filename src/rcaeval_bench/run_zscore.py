"""E1 with the z-score baseline: python -m rcaeval_bench.run_zscore [system]"""

import sys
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
from rcaeval_bench.features import WINDOWS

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


def main(system: str = "ob") -> None:
    rows, per_case = [], []
    for window in WINDOWS:
        table = pd.read_parquet(FEATURES / f"window_{window:03d}.parquet")
        table = table[table["system"] == system].reset_index(drop=True)
        scores = zscore_scores(table)

        for rule in ("calibrated", "fixed_3sigma"):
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
            rows.append(
                {
                    "window": window,
                    "rule": rule,
                    "threshold": np.mean(thresholds),
                    **summarize(metrics, outcomes),
                }
            )
            per_case.append(outcomes.assign(window=window, rule=rule))

    RESULTS.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / f"e1_zscore_{system}.csv", index=False)
    pd.concat(per_case).to_csv(RESULTS / f"e1_zscore_{system}_cases.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
