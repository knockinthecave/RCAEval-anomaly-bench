"""평가: 서비스별 경보를 만들고, 임계값을 정하고, 케이스를 판정한다.

- 서비스 경보: 그 서비스의 점수가 임계값을 3회 연속 넘음.
- 시스템 경보: 서비스 경보가 하나라도 있음.
- 임계값: 주입 직전 120초에 시스템 경보가 난 케이스가 10% 이하가 되는 가장 낮은 값.
- 케이스 판정: 사전 경보 → 탐지(장애를 주입한 서비스의 경보) → 놓침 순서로 적용한다.
"""

import numpy as np
import pandas as pd

from dataset.features import FEATURE_COLUMNS, FEATURE_NAMES, KINDS

CONSECUTIVE = 3
MAX_PRE_ALARM_RATE = 0.10
# 사전 경보는 케이스 길이와 상관없이 주입 직전의 같은 길이에서만 센다.
PRE_ALARM_SECONDS = 120


def zscore_scores(table: pd.DataFrame) -> np.ndarray:
    """z-score 점수: 서비스의 지표별 윈도우 평균 중 가장 큰 절댓값."""
    columns = [FEATURE_COLUMNS[FEATURE_NAMES.index(f"{kind}_mean")] for kind in KINDS]
    return table[columns].abs().max(axis=1).to_numpy()


def pre_alarm_span(ends: np.ndarray, inject_time: np.ndarray | int) -> np.ndarray:
    """사전 경보를 세는 구간(주입 직전)인지 표시한다."""
    return (ends >= inject_time - PRE_ALARM_SECONDS) & (ends < inject_time)


def sustained_scores(table: pd.DataFrame, scores: np.ndarray, rows: np.ndarray) -> pd.DataFrame:
    """고른 행만으로, 서비스마다 연속 3개 윈도우가 함께 넘는 값을 구한다.

    돌려주는 표의 sustained가 임계값보다 크면 그 window_end에 서비스 경보가 있다.
    고르지 않은 윈도우는 연속 횟수에 들어가지 않는다.
    """
    columns = ["case_id", "service", "injected", "window_end", "inject_time"]
    frame = table.loc[rows, columns].assign(score=scores[rows])
    frame = frame.sort_values(["case_id", "service", "window_end"], ignore_index=True)
    groups = frame.groupby(["case_id", "service"], sort=False)["score"]
    previous = [groups.shift(step) for step in range(CONSECUTIVE)]
    # 앞 윈도우가 모자란 행은 NaN이 되어 경보가 될 수 없다.
    frame["sustained"] = np.min(np.column_stack(previous), axis=1)
    return frame.dropna(subset=["sustained"])


def case_peaks(table: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    """케이스마다 주입 직전 구간에서 어느 서비스든 낸 최고 지속 점수."""
    before = pre_alarm_span(table["window_end"], table["inject_time"]).to_numpy()
    peaks = sustained_scores(table, scores, before).groupby("case_id")["sustained"].max()
    return peaks.reindex(table["case_id"].unique(), fill_value=-np.inf)


def fit_threshold(peaks: np.ndarray, max_rate: float = MAX_PRE_ALARM_RATE) -> float:
    """사전 경보 케이스 비율이 max_rate 이하가 되는 가장 낮은 임계값."""
    descending = np.sort(np.asarray(peaks))[::-1]
    return float(descending[int(np.floor(max_rate * len(descending)))])


def evaluate(table: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """케이스마다 판정(status), 탐지 지연(delay), 시스템 수준 탐지를 돌려준다.

    status는 pre_alarm(사전 경보), detected(탐지), missed(놓침) 중 하나다.
    system_detected는 사전 경보가 아닌 케이스에서 주입 후 어느 서비스든 경보가 있었는지다.
    """
    after = (table["window_end"] > table["inject_time"]).to_numpy()
    alarms = sustained_scores(table, scores, after)
    alarms = alarms[alarms["sustained"] > threshold]
    delays = alarms["window_end"] - alarms["inject_time"]
    first = delays[alarms["injected"]].groupby(alarms["case_id"]).min()

    cases = table[["case_id", "system", "fault_type"]].drop_duplicates("case_id")
    cases = cases.set_index("case_id")
    early = case_peaks(table, scores).reindex(cases.index) > threshold
    detected = ~early & cases.index.isin(first.index)
    cases["status"] = np.select([early, detected], ["pre_alarm", "detected"], "missed")
    cases["delay"] = first.reindex(cases.index).where(detected)
    cases["system_detected"] = ~early & cases.index.isin(alarms["case_id"])
    return cases.reset_index()


def summarize(outcomes: pd.DataFrame) -> dict[str, float]:
    """케이스 판정을 사전 경보, 놓침, 탐지 지연 중앙값으로 요약한다."""
    status = outcomes["status"].value_counts()
    return {
        "cases": len(outcomes),
        "pre_alarm": int(status.get("pre_alarm", 0)),
        "missed": int(status.get("missed", 0)),
        "detected": int(status.get("detected", 0)),
        "median_delay": float(outcomes["delay"].median()),
        "system_detected": int(outcomes["system_detected"].sum()),
    }


def common_delay(first: pd.DataFrame, second: pd.DataFrame) -> dict[str, float]:
    """두 모델이 모두 탐지한 케이스만으로 각각의 지연 중앙값을 구한다."""
    both = first.merge(second, on="case_id", suffixes=("_first", "_second"))
    both = both[(both["status_first"] == "detected") & (both["status_second"] == "detected")]
    return {
        "common_cases": len(both),
        "first_delay": float(both["delay_first"].median()),
        "second_delay": float(both["delay_second"].median()),
    }
