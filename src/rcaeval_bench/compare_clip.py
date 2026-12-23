"""Compare clip limits with the z-score baseline, using only outer-training cases.

python -m rcaeval_bench.compare_clip
"""

from pathlib import Path

import pandas as pd

from rcaeval_bench.data import iter_case_dirs, load_case
from rcaeval_bench.evaluation import evaluate, fit_threshold, pre_injection_peaks, zscore_scores
from rcaeval_bench.features import WINDOWS, case_features

CLIPS = (20.0, 50.0, 100.0)
RESULTS = Path("results")


def inner_validation(table: pd.DataFrame) -> list[dict]:
    """For every outer fold, cross-validate inside its training repetitions only."""
    scores = zscore_scores(table)
    repetition = table["repetition"]
    rows = []
    for outer in sorted(repetition.unique()):
        outcomes, f1 = [], []
        for inner in sorted(set(repetition) - {outer}):
            fit = (~repetition.isin([outer, inner])).to_numpy()
            held = (repetition == inner).to_numpy()
            threshold = fit_threshold(pre_injection_peaks(table[fit], scores[fit]))
            metrics, fold_outcomes = evaluate(table[held], scores[held], threshold)
            outcomes += fold_outcomes
            f1.append(metrics["f1"])
        frame = pd.DataFrame(outcomes)
        rows.append(
            {
                "outer_fold": outer,
                "cases": len(frame),
                "detected": int((frame["status"] == "detected").sum()),
                "missed": int((frame["status"] == "missed").sum()),
                "pre_alarm": int((frame["status"] == "pre_alarm").sum()),
                "median_delay": frame["delay"].astype("float64").median(),
                "f1": sum(f1) / len(f1),
            }
        )
    return rows


def main() -> None:
    cases = [load_case(d, system) for system, d in iter_case_dirs(Path("data"))]
    rows = []
    for clip in CLIPS:
        for window in WINDOWS:
            table = pd.concat([case_features(c, window, clip) for c in cases], ignore_index=True)
            for system, part in table.groupby("system", sort=False):
                rows += [
                    {"clip": clip, "window": window, "system": system, **row}
                    for row in inner_validation(part.reset_index(drop=True))
                ]

    result = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    result.to_csv(RESULTS / "clip_comparison.csv", index=False)

    total = result.groupby(["window", "system", "clip"]).agg(
        detected=("detected", "sum"),
        missed=("missed", "sum"),
        pre_alarm=("pre_alarm", "sum"),
        cases=("cases", "sum"),
        median_delay=("median_delay", "mean"),
        f1=("f1", "mean"),
    )
    share = total[["detected", "missed", "pre_alarm"]].div(total["cases"], axis=0) * 100
    print(pd.concat([share.round(1), total[["median_delay", "f1"]].round(3)], axis=1).to_string())

    at_60 = (
        result[result["window"] == 60]
        .groupby(["outer_fold", "clip"])
        .agg(detected=("detected", "sum"), delay=("median_delay", "mean"))
    )
    print("\nchoice per outer fold at 60 s (all systems)")
    for fold, group in at_60.groupby(level="outer_fold"):
        best = group.sort_values(["detected", "delay"], ascending=[False, True]).index[0][1]
        print(fold, "->", best, group["detected"].tolist(), group["delay"].round(1).tolist())


if __name__ == "__main__":
    main()
