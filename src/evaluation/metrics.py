"""평가: 모델의 점수를 받아 임계값을 정하고 성능을 계산한다.

- 임계값: 장애 직전 120초에 경보가 난 케이스가 10% 이하가 되는 가장 낮은 값.
- 경보: 점수가 임계값을 3회 연속 넘을 때.
- 케이스 결과: 사전 경보 / 탐지(지연 시간) / 놓침.
- 윈도우 지표: 정밀도, 재현율, F1, 오탐률, 주입 후 구간별 재현율.
"""

import numpy as np
import pandas as pd

from dataset.features import FEATURE_COLUMNS, FEATURE_NAMES, KINDS

CONSECUTIVE = 3
MAX_PRE_ALARM_RATE = 0.10
FIXED_SIGMA = 3.0
# 사전 경보는 케이스 길이와 상관없이 주입 직전의 같은 길이에서만 센다.
PRE_ALARM_SECONDS = 120
# 주입 후 경과 시간(초). 구간마다 재현율을 따로 계산한다.
ONSET_SPANS = ((0, 30), (30, 60), (60, 120), (120, None))


def zscore_scores(table: pd.DataFrame) -> np.ndarray:
    """z-score 점수: 지표 종류별 윈도우 평균 중 절댓값이 가장 큰 값."""
    columns = [
        FEATURE_COLUMNS[FEATURE_NAMES.index(f"{kind}_mean_{aggregate}")]
        for kind in KINDS
        for aggregate in ("max", "min")
    ]
    return table[columns].abs().max(axis=1).to_numpy()


def persistent_peak(scores: np.ndarray) -> float:
    """연속 CONSECUTIVE개 윈도우가 함께 넘을 수 있는 가장 높은 값."""
    if len(scores) < CONSECUTIVE:
        return -np.inf
    runs = np.lib.stride_tricks.sliding_window_view(scores, CONSECUTIVE)
    return float(runs.min(axis=1).max())


def fit_threshold(peaks: np.ndarray, max_rate: float = MAX_PRE_ALARM_RATE) -> float:
    """사전 경보 케이스 비율이 max_rate 이하가 되는 가장 낮은 임계값."""
    descending = np.sort(peaks)[::-1]
    return float(descending[int(np.floor(max_rate * len(descending)))])


def pre_alarm_span(ends: np.ndarray, inject_time: np.ndarray | int) -> np.ndarray:
    """사전 경보를 세는 구간(주입 직전)인지 표시한다."""
    return (ends >= inject_time - PRE_ALARM_SECONDS) & (ends < inject_time)


def pre_injection_peaks(table: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """케이스마다 주입 직전 구간의 최고 지속 점수를 구한다."""
    frame = table[["case_id", "window_end", "inject_time"]].assign(score=scores)
    before = frame[pre_alarm_span(frame["window_end"], frame["inject_time"])]
    return np.array(
        [persistent_peak(g["score"].to_numpy()) for _, g in before.groupby("case_id", sort=False)]
    )


def case_outcome(
    ends: np.ndarray, scores: np.ndarray, inject_time: int, threshold: float
) -> tuple[str, int | None]:
    """케이스를 pre_alarm(사전 경보), detected(탐지, 지연), missed(놓침)로 판정한다."""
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
    """윈도우 단위 정밀도, 재현율, F1, 오탐률. 라벨 -1은 제외한다."""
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


def onset_recall(since_injection: np.ndarray, alarms: np.ndarray) -> dict[str, float]:
    """주입 후 구간별로 임계값을 넘은 윈도우의 비율."""
    recalls = {}
    for start, stop in ONSET_SPANS:
        inside = since_injection >= start
        if stop is not None:
            inside &= since_injection < stop
        name = f"recall_{start}_{stop or 'end'}"
        recalls[name] = float(alarms[inside].mean()) if inside.any() else np.nan
    return recalls


def evaluate(table: pd.DataFrame, scores: np.ndarray, threshold: float) -> tuple[dict, list[dict]]:
    """임계값 하나로 테스트 묶음의 윈도우 지표와 케이스별 결과를 계산한다."""
    alarms = scores > threshold
    metrics = window_metrics(table["label"].to_numpy(), alarms)
    metrics |= onset_recall((table["window_end"] - table["inject_time"]).to_numpy(), alarms)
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
