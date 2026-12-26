"""피처 추출: 서비스 하나의 60초 윈도우를 25개의 숫자로 요약한다.

- 대상 서비스는 CPU와 메모리 열이 모두 있는 이름이다(main 제외).
- 지표 5종(cpu, mem, latency, error, workload)마다 평균, 최대, 최소, 표준편차, 기울기를 구한다.
- 없는 지표는 0으로 두고, 있는지 알려주는 플래그는 두지 않는다.
- 서비스·시스템 이름은 피처에 넣지 않아 모든 서비스가 모델 하나를 같이 쓴다.
- 라벨은 D에 따라 달라지므로 테이블에 저장하지 않고 add_labels로 붙인다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dataset.loader import Case
from dataset.preprocess import BASELINE_SECONDS, normalize

WINDOW = 60
STRIDE = 5
FIRST_WINDOW_END = BASELINE_SECONDS + WINDOW  # 케이스 시작 후 첫 평가 시점(초)

KINDS = ("cpu", "mem", "latency", "error", "workload")
STATS = ("mean", "max", "min", "std", "slope")
# 지표 종류마다 앞에 적은 열부터 찾아 하나만 쓴다.
SUFFIXES = {
    "cpu": ("cpu",),
    "mem": ("mem",),
    "latency": ("latency-90", "latency"),
    "error": ("error",),
    "workload": ("workload", "load"),
}
NOT_A_SERVICE = {"main"}

FEATURE_NAMES = [f"{kind}_{stat}" for kind in KINDS for stat in STATS]
FEATURE_COLUMNS = [f"f{i:03d}" for i in range(1, len(FEATURE_NAMES) + 1)]


def target_services(columns: pd.Index) -> list[str]:
    """CPU와 메모리 열이 모두 있는 서비스 이름."""
    names = {column.rsplit("_", 1)[0] for column in columns} - NOT_A_SERVICE
    return sorted(n for n in names if f"{n}_cpu" in columns and f"{n}_mem" in columns)


def service_values(data: pd.DataFrame, service: str) -> np.ndarray:
    """서비스의 (시각 × 지표 5종) 배열. 없는 지표는 NaN 열이다."""
    values = np.full((len(data), len(KINDS)), np.nan)
    for k, kind in enumerate(KINDS):
        for suffix in SUFFIXES[kind]:
            column = f"{service}_{suffix}"
            if column in data.columns:
                values[:, k] = data[column].to_numpy()
                break
    return values


def extract_window(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """(시각 × 지표 5종) 윈도우 하나를 피처 벡터로 요약한다. 값이 없으면 0."""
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

    maximum = np.where(valid, values, -np.inf).max(axis=0)
    minimum = np.where(valid, values, np.inf).min(axis=0)
    stats = np.column_stack([mean, maximum, minimum, std, slope])
    return np.where(np.isfinite(stats), stats, 0.0).ravel()


def table_path(root: Path) -> Path:
    """피처 테이블 파일 경로."""
    return root / "service_window_060.parquet"


def case_features(case: Case) -> pd.DataFrame:
    """케이스 하나의 (서비스, 윈도우) 테이블. t에서 끝나는 윈도우는 (t - 60, t] 구간이다."""
    data = normalize(case.data)
    times = data.index.to_numpy()
    ends = np.arange(times[0] + FIRST_WINDOW_END, times[-1] + 1, STRIDE)
    starts = np.searchsorted(times, ends - WINDOW, side="right")
    stops = np.searchsorted(times, ends, side="right")

    tables = []
    for service in target_services(case.data.columns):
        values = service_values(data, service)
        vectors = [
            extract_window(times[a:b], values[a:b]) for a, b in zip(starts, stops, strict=True)
        ]
        meta = pd.DataFrame(
            {
                "system": case.system,
                "case_id": case.case_id,
                "fault_type": case.fault_type,
                "repetition": case.repetition,
                "inject_time": case.inject_time,
                "service": service,
                "injected": service == case.service,
                "window_end": ends,
            }
        )
        tables.append(pd.concat([meta, pd.DataFrame(vectors, columns=FEATURE_COLUMNS)], axis=1))
    return pd.concat(tables, ignore_index=True)


def add_labels(table: pd.DataFrame, delay: int) -> pd.DataFrame:
    """학습용 라벨을 붙인다. 0 정상, 1 장애, -1 학습에서 제외.

    주입 전은 모두 정상이다. 주입 후에는 장애를 주입한 서비스의 delay초 이후만 장애이고,
    그 전 구간과 나머지 서비스는 정답이 없어 제외한다.
    """
    since = table["window_end"] - table["inject_time"]
    label = np.where(since < 0, 0, np.where(table["injected"] & (since >= delay), 1, -1))
    return table.assign(label=label)
