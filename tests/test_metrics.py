"""평가 테스트: 임계값, 3회 연속 경보, 지연, 지표 계산을 확인한다."""

import numpy as np
import pandas as pd
import pytest

from dataset.features import FEATURE_COLUMNS, FEATURE_NAMES
from evaluation.metrics import (
    case_outcome,
    fit_threshold,
    onset_recall,
    persistent_peak,
    window_metrics,
    zscore_scores,
)


def test_persistent_peak_needs_three_consecutive_windows():
    assert persistent_peak(np.array([9.0, 9.0, 1.0, 9.0, 9.0])) == 1.0
    assert persistent_peak(np.array([1.0, 5.0, 6.0, 7.0, 1.0])) == 5.0
    assert persistent_peak(np.array([9.0, 9.0])) == -np.inf


def test_fit_threshold_is_the_lowest_value_meeting_the_case_rate():
    peaks = np.arange(20.0)  # 20케이스 중 최대 2개만 경보 허용
    threshold = fit_threshold(peaks, max_rate=0.10)

    assert threshold == 17.0
    assert np.mean(peaks > threshold) <= 0.10
    assert np.mean(peaks > threshold - 0.5) > 0.10


def outcome(scores, inject=100):
    ends = np.arange(80, 80 + 5 * len(scores), 5)
    return case_outcome(ends, np.array(scores, dtype=float), inject, threshold=1.0)


def test_delay_is_measured_at_the_third_window_after_injection():
    # 윈도우 끝 시각(window_end): 80 85 90 95 100 105 110 115 120
    assert outcome([0, 0, 0, 0, 0, 2, 2, 2, 2]) == ("detected", 15)


def test_windows_up_to_injection_do_not_count_towards_the_delay():
    assert outcome([0, 0, 0, 2, 2, 2, 2, 2, 0]) == ("detected", 15)


def test_pre_alarm_and_missed_cases_have_no_delay():
    assert outcome([2, 2, 2, 0, 0, 2, 2, 2, 2])[0] == "pre_alarm"
    assert outcome([0, 0, 0, 0, 0, 2, 2, 0, 2]) == ("missed", None)


def test_alarms_older_than_the_pre_alarm_span_are_not_counted():
    ends = np.arange(0, 205, 5)
    scores = np.where(ends < 60, 2.0, 0.0)  # 주입 120초보다 이전에만 경보
    assert case_outcome(ends, scores, 200, threshold=1.0)[0] == "missed"


def test_onset_recall_splits_the_time_after_injection():
    since = np.array([-5, 0, 25, 30, 60, 115, 120, 500])
    alarms = np.array([True, False, True, True, False, True, True, True])

    assert onset_recall(since, alarms) == {
        "recall_0_30": 0.5,
        "recall_30_60": 1.0,
        "recall_60_120": 0.5,
        "recall_120_end": 1.0,
    }


def test_window_metrics_ignore_the_transition_label():
    labels = np.array([0, 0, -1, 1, 1])
    alarms = np.array([True, False, True, True, False])

    assert window_metrics(labels, alarms) == pytest.approx(
        {"precision": 0.5, "recall": 0.5, "f1": 0.5, "false_positive_rate": 0.5}
    )


def test_zscore_uses_only_the_mean_statistic():
    table = pd.DataFrame(np.zeros((1, 80)), columns=FEATURE_COLUMNS)
    table[FEATURE_COLUMNS[FEATURE_NAMES.index("mem_mean_min")]] = -4.0
    table[FEATURE_COLUMNS[FEATURE_NAMES.index("cpu_max_max")]] = 19.0

    assert zscore_scores(table).tolist() == [4.0]
