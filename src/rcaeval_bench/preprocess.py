"""Per-case normalization against the first seconds of the case."""

import numpy as np
import pandas as pd

from rcaeval_bench.data import metric_kind

BASELINE_SECONDS = 120
CLIP = 20.0  # primary results
SENSITIVITY_CLIPS = (50.0, 100.0)  # reported next to them
UNIT_FLOOR = 1.0
RELATIVE_FLOOR = 0.05
EPSILON = 1e-6


def normalize(data: pd.DataFrame, clip: float = CLIP) -> pd.DataFrame:
    """Return clipped z-scores using only the baseline rows for mean and spread.

    Columns with no value at all in the baseline cannot be scaled and are dropped.
    """
    baseline = data[data.index < data.index[0] + BASELINE_SECONDS]
    baseline = baseline.dropna(axis="columns", how="all")
    mean = baseline.mean()
    std = baseline.std(ddof=0)

    floor = RELATIVE_FLOOR * mean.abs() + EPSILON
    for column in baseline.columns:
        kind = metric_kind(column)
        idle = bool((baseline[column].dropna() == 0).all())
        if kind == "error" or (kind == "workload" and idle):
            floor[column] = UNIT_FLOOR

    scale = np.maximum(std, floor)
    return ((data[baseline.columns] - mean) / scale).clip(-clip, clip)
