"""전처리: 각 값을 "그 케이스의 평소보다 얼마나 벗어났는가"로 바꾼다.

- 케이스의 처음 120초를 평소(정상)로 보고 평균과 표준편차를 구한다.
- 에러 열은 처음 기록되기 전을 에러 0건으로 본다.
- 표준편차가 너무 작으면 하한을 둬서 값이 폭증하지 않게 한다.
- 결과는 ±20(민감도 분석은 50, 100)에서 자른다.
"""

import numpy as np
import pandas as pd

from dataset.loader import metric_kind

BASELINE_SECONDS = 120
CLIP = 20.0  # 주 결과에 쓰는 상한
SENSITIVITY_CLIPS = (50.0, 100.0)  # 함께 보고하는 민감도 분석용 상한
UNIT_FLOOR = 1.0
RELATIVE_FLOOR = 0.05
EPSILON = 1e-6


def normalize(data: pd.DataFrame, clip: float = CLIP) -> pd.DataFrame:
    """평소 구간의 평균·표준편차로 z값을 만들고 ±clip에서 자른다.

    에러 열의 처음 값이 나오기 전은 0으로 채운다(에러가 나기 전에는 기록이 없다고 가정).
    그 밖에 평소 구간에 값이 하나도 없는 열은 기준을 만들 수 없어 버린다.
    """
    errors = [column for column in data.columns if metric_kind(column) == "error"]
    data = data.fillna(dict.fromkeys(errors, 0.0))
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
