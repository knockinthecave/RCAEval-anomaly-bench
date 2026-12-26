"""평가 테스트: 서비스 단위 경보, 임계값, 케이스 판정, 지연을 확인한다."""

import numpy as np
import pandas as pd
import pytest

from dataset.features import FEATURE_COLUMNS, FEATURE_NAMES
from evaluation.metrics import (
    case_peaks,
    common_delay,
    evaluate,
    fit_threshold,
    summarize,
    zscore_scores,
)

ENDS = np.arange(80, 125, 5)  # 주입 시각 100 기준: 80 85 90 95 | 100 105 110 115 120
QUIET = [0] * len(ENDS)


def run(injected: list, other: list = QUIET, case_id: str = "c") -> pd.Series:
    """장애 서비스 a와 다른 서비스 b의 점수로 케이스 하나를 판정한다."""
    table, scores = make_table({"a": injected, "b": other}, case_id)
    return evaluate(table, scores, threshold=1.0).iloc[0]


def make_table(services: dict, case_id: str = "c") -> tuple[pd.DataFrame, np.ndarray]:
    frames = [
        pd.DataFrame(
            {
                "case_id": case_id,
                "system": "ob",
                "fault_type": "cpu",
                "inject_time": 100,
                "service": name,
                "injected": name == "a",
                "window_end": ENDS,
            }
        )
        for name in services
    ]
    scores = np.concatenate([np.array(v, dtype=float) for v in services.values()])
    return pd.concat(frames, ignore_index=True), scores


def test_delay_is_measured_at_the_third_window_after_injection():
    outcome = run([0, 0, 0, 0, 0, 2, 2, 2, 2])
    assert (outcome["status"], outcome["delay"]) == ("detected", 15)


def test_windows_up_to_injection_do_not_count_towards_the_delay():
    outcome = run([0, 0, 0, 2, 2, 2, 2, 2, 0])
    assert (outcome["status"], outcome["delay"]) == ("detected", 15)


def test_an_alarm_of_any_service_before_injection_is_a_pre_alarm():
    outcome = run([0, 0, 0, 0, 0, 2, 2, 2, 2], other=[2, 2, 2, 0, 0, 0, 0, 0, 0])
    assert outcome["status"] == "pre_alarm"
    assert np.isnan(outcome["delay"])
    assert not outcome["system_detected"]


def test_an_alarm_of_another_service_after_injection_is_still_a_miss():
    outcome = run(QUIET, other=[0, 0, 0, 0, 0, 2, 2, 2, 0])
    assert outcome["status"] == "missed"
    assert outcome["system_detected"]


def test_alarms_need_three_consecutive_windows_of_one_service():
    outcome = run([0, 0, 0, 0, 0, 2, 2, 0, 2], other=[0, 0, 0, 0, 0, 0, 0, 2, 0])
    assert outcome["status"] == "missed"
    assert not outcome["system_detected"]


def test_alarms_older_than_the_pre_alarm_span_are_not_counted():
    ends = np.arange(0, 205, 5)
    table = pd.DataFrame(
        {
            "case_id": "c",
            "system": "ob",
            "fault_type": "cpu",
            "inject_time": 200,
            "service": "a",
            "injected": True,
            "window_end": ends,
        }
    )
    scores = np.where(ends < 60, 2.0, 0.0)  # 주입 120초보다 이전에만 경보

    assert evaluate(table, scores, threshold=1.0)["status"].tolist() == ["missed"]


def test_row_order_does_not_change_the_result():
    table, scores = make_table({"a": [0, 0, 0, 0, 0, 2, 2, 2, 2], "b": QUIET})
    order = np.random.default_rng(0).permutation(len(table))
    shuffled = table.iloc[order].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        evaluate(shuffled, scores[order], 1.0), evaluate(table, scores, 1.0)
    )


def test_case_peak_is_the_highest_sustained_score_of_any_service():
    table, scores = make_table({"a": [5, 6, 7, 1, 9, 9, 9, 9, 9], "b": [8, 8, 2, 8, 0, 0, 0, 0, 0]})

    assert case_peaks(table, scores).tolist() == [5.0]


def test_fit_threshold_is_the_lowest_value_meeting_the_case_rate():
    peaks = np.arange(20.0)  # 20케이스 중 최대 2개만 경보 허용
    threshold = fit_threshold(peaks, max_rate=0.10)

    assert threshold == 17.0
    assert np.mean(peaks > threshold) <= 0.10
    assert np.mean(peaks > threshold - 0.5) > 0.10


def outcomes(statuses: list, delays: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": [f"c{i}" for i in range(len(statuses))],
            "status": statuses,
            "delay": delays,
            "system_detected": [s == "detected" for s in statuses],
        }
    )


def test_summary_counts_and_median_delay():
    summary = summarize(
        outcomes(["detected", "detected", "missed", "pre_alarm"], [10, 30, np.nan, np.nan])
    )

    assert summary == {
        "cases": 4,
        "pre_alarm": 1,
        "missed": 1,
        "detected": 2,
        "median_delay": 20.0,
        "system_detected": 2,
    }


def test_common_delay_uses_only_cases_detected_by_both():
    first = outcomes(["detected", "detected", "detected"], [10, 20, 90])
    second = outcomes(["detected", "detected", "missed"], [30, 40, np.nan])

    assert common_delay(first, second) == pytest.approx(
        {"common_cases": 2, "first_delay": 15.0, "second_delay": 35.0}
    )


def test_zscore_uses_only_the_mean_statistic():
    table = pd.DataFrame(np.zeros((1, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    table[FEATURE_COLUMNS[FEATURE_NAMES.index("mem_mean")]] = -4.0
    table[FEATURE_COLUMNS[FEATURE_NAMES.index("cpu_max")]] = 19.0

    assert zscore_scores(table).tolist() == [4.0]
