"""피처 추출: 윈도우 하나를 80개의 숫자로 요약한다.

- 지표 열마다 평균, 최대, 최소, 표준편차, 기울기를 구한다.
- 같은 지표 종류끼리 최댓값, 최솟값, 3을 넘는 비율로 묶는다.
- 서비스 수가 달라도 길이가 같아서 여러 시스템에 같은 모델을 쓸 수 있다.
- 윈도우마다 라벨(0 정상, 1 장애, -1 학습·F1 제외)을 붙인다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dataset.loader import Case, metric_kind
from dataset.preprocess import BASELINE_SECONDS, CLIP, normalize

WINDOWS = (10, 30, 60, 120)
STRIDE = 5
FIRST_WINDOW_END = BASELINE_SECONDS + max(WINDOWS)  # 케이스 시작 후 첫 평가 시점(초)
LABEL_DELAY = max(WINDOWS)  # 주입 후 학습·F1에서 빼는 시간(초)
THRESHOLD = 3.0

KINDS = ("cpu", "mem", "latency", "error", "workload")
STATS = ("mean", "max", "min", "std", "slope")
AGGREGATES = ("max", "min", "ratio")

FEATURE_NAMES = [f"{k}_{s}_{a}" for k in KINDS for s in STATS for a in AGGREGATES]
FEATURE_NAMES += [f"{k}_present" for k in KINDS]
FEATURE_COLUMNS = [f"f{i:03d}" for i in range(1, len(FEATURE_NAMES) + 1)]


def column_stats(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """(통계 5종 × 열 수) 배열을 돌려준다. 값이 부족한 열은 NaN."""
    valid = ~np.isnan(values)
    count = valid.sum(axis=0)
    filled = np.where(valid, values, 0.0)
    time = np.where(valid, times[:, None].astype("float64"), 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = filled.sum(axis=0) / count
        time_mean = time.sum(axis=0) / count
        deviation = np.where(valid, values - mean, 0.0)
        time_deviation = np.where(valid, time - time_mean, 0.0)
        std = np.sqrt((deviation**2).sum(axis=0) / count)
        slope = (time_deviation * deviation).sum(axis=0) / (time_deviation**2).sum(axis=0)

    maximum = np.where(count > 0, np.where(valid, values, -np.inf).max(axis=0), np.nan)
    minimum = np.where(count > 0, np.where(valid, values, np.inf).min(axis=0), np.nan)
    return np.vstack([mean, maximum, minimum, std, slope])


def extract_window(times: np.ndarray, values: np.ndarray, kinds: list[str]) -> np.ndarray:
    """정규화된 윈도우 하나를 피처 벡터로 요약한다."""
    stats = column_stats(times, values)
    kinds = np.asarray(kinds)
    aggregated = np.zeros((len(KINDS), len(STATS), len(AGGREGATES)))
    present = np.zeros(len(KINDS))

    for k, kind in enumerate(KINDS):
        selected = stats[:, kinds == kind]
        for s, row in enumerate(selected):
            finite = row[np.isfinite(row)]
            if finite.size:
                ratio = np.mean(np.abs(finite) > THRESHOLD)
                aggregated[k, s] = finite.max(), finite.min(), ratio
                present[k] = 1.0

    return np.concatenate([aggregated.ravel(), present])


def table_path(root: Path, window: int, clip: float = CLIP) -> Path:
    """피처 테이블 파일 경로."""
    return root / f"clip_{int(clip):03d}" / f"window_{window:03d}.parquet"


def case_features(case: Case, window: int, clip: float = CLIP) -> pd.DataFrame:
    """케이스 하나의 피처 테이블. t에서 끝나는 윈도우는 (t - window, t] 구간을 담는다."""
    data = normalize(case.data, clip)
    times = data.index.to_numpy()
    values = data.to_numpy()
    kinds = [metric_kind(column) for column in data.columns]

    ends = np.arange(times[0] + FIRST_WINDOW_END, times[-1] + 1, STRIDE)
    starts = np.searchsorted(times, ends - window, side="right")
    stops = np.searchsorted(times, ends, side="right")
    vectors = [
        extract_window(times[a:b], values[a:b], kinds) for a, b in zip(starts, stops, strict=True)
    ]

    # 0: 주입 전, 1: 주입 후 충분히 지남, -1: 그 사이(모든 윈도우 길이에서 동일하게 제외)
    label = np.where(
        ends < case.inject_time, 0, np.where(ends - case.inject_time >= LABEL_DELAY, 1, -1)
    )
    meta = pd.DataFrame(
        {
            "system": case.system,
            "case_id": case.case_id,
            "fault_type": case.fault_type,
            "repetition": case.repetition,
            "inject_time": case.inject_time,
            "window_end": ends,
            "label": label,
        }
    )
    return pd.concat([meta, pd.DataFrame(vectors, columns=FEATURE_COLUMNS)], axis=1)
