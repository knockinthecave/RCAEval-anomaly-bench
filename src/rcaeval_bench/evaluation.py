"""Model-independent evaluation: every model only has to give one score per window."""

import numpy as np
import pandas as pd

from rcaeval_bench.features import FEATURE_COLUMNS, FEATURE_NAMES, KINDS

CONSECUTIVE = 3
MAX_PRE_ALARM_RATE = 0.10
FIXED_SIGMA = 3.0
# Pre-injection alarms are counted over the same span in every case, however long it is.
PRE_ALARM_SECONDS = 120


def zscore_scores(table: pd.DataFrame) -> np.ndarray:
    """Largest absolute value among the per-kind aggregates of the window mean."""
    columns = [
        FEATURE_COLUMNS[FEATURE_NAMES.index(f"{kind}_mean_{aggregate}")]
        for kind in KINDS
        for aggregate in ("max", "min")
    ]
    return table[columns].abs().max(axis=1).to_numpy()


def persistent_peak(scores: np.ndarray) -> float:
    """Highest threshold-crossing level held for CONSECUTIVE windows in a row."""
    if len(scores) < CONSECUTIVE:
        return -np.inf
    runs = np.lib.stride_tricks.sliding_window_view(scores, CONSECUTIVE)
    return float(runs.min(axis=1).max())


def fit_threshold(peaks: np.ndarray, max_rate: float = MAX_PRE_ALARM_RATE) -> float:
    """Lowest threshold at which at most max_rate of the cases raise a pre-injection alarm."""
    descending = np.sort(peaks)[::-1]
    return float(descending[int(np.floor(max_rate * len(descending)))])


def pre_alarm_span(ends: np.ndarray, inject_time: np.ndarray | int) -> np.ndarray:
    return (ends >= inject_time - PRE_ALARM_SECONDS) & (ends < inject_time)


def pre_injection_peaks(table: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    frame = table[["case_id", "window_end", "inject_time"]].assign(score=scores)
    before = frame[pre_alarm_span(frame["window_end"], frame["inject_time"])]
    return np.array(
        [persistent_peak(g["score"].to_numpy()) for _, g in before.groupby("case_id", sort=False)]
    )


def case_outcome(
    ends: np.ndarray, scores: np.ndarray, inject_time: int, threshold: float
) -> tuple[str, int | None]:
    """Classify one case as pre_alarm, detected (with delay) or missed."""
    if persistent_peak(scores[pre_alarm_span(ends, inject_time)]) > threshold:
        return "pre_alarm", None

    after = ends > inject_time
    run = 0
    for end, score in zip(ends[after], scores[after], strict=True):
        run = run + 1 if score > threshold else 0
        if run == CONSECUTIVE:
            return "detected", int(end - inject_time)
    return "missed", None


def window_metrics(labels: np.ndarray, alarms: np.ndarray) -> dict[str, float]:
    positive = labels == 1
    negative = labels == 0
    hits = int((alarms & positive).sum())
    false = int((alarms & negative).sum())
    precision = hits / (hits + false) if hits + false else 0.0
    recall = hits / positive.sum() if positive.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(false / negative.sum()) if negative.any() else 0.0,
    }


def evaluate(table: pd.DataFrame, scores: np.ndarray, threshold: float) -> tuple[dict, list[dict]]:
    """Window metrics and per-case outcomes of one test set at one threshold."""
    metrics = window_metrics(table["label"].to_numpy(), scores > threshold)
    frame = table[["case_id", "window_end", "inject_time"]].assign(score=scores)
    outcomes = []
    for case_id, group in frame.groupby("case_id", sort=False):
        status, delay = case_outcome(
            group["window_end"].to_numpy(),
            group["score"].to_numpy(),
            group["inject_time"].iloc[0],
            threshold,
        )
        outcomes.append({"case_id": case_id, "status": status, "delay": delay})
    return metrics, outcomes
