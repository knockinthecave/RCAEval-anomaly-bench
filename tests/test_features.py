"""피처 추출 테스트: 통계 값, 라벨, 미래 값과 주입 시각 누수가 없는지 확인한다."""

import numpy as np
import pandas as pd
import pytest

from dataset.features import (
    FEATURE_COLUMNS,
    FEATURE_NAMES,
    WINDOWS,
    case_features,
    extract_window,
)
from dataset.loader import Case


def feature(vector: np.ndarray, name: str) -> float:
    return vector[FEATURE_NAMES.index(name)]


def make_case(data: pd.DataFrame, inject_time: int = 1600) -> Case:
    return Case("ob", "a", "cpu", 2, inject_time, data)


def random_data(length: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    columns = ["a_cpu", "b_cpu", "a_mem", "a_latency-50", "a_error", "a_load"]
    index = pd.Index(np.arange(1000, 1000 + length), name="time")
    return pd.DataFrame(rng.random((length, len(columns))), index=index, columns=columns)


def test_there_are_80_features():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == len(FEATURE_COLUMNS) == 80
    assert (FEATURE_COLUMNS[0], FEATURE_COLUMNS[-1]) == ("f001", "f080")


def test_extract_window_statistics_and_aggregates():
    times = np.arange(10)
    values = np.column_stack([np.arange(10.0), np.full(10, -5.0)])
    vector = extract_window(times, values, ["cpu", "cpu"])

    assert feature(vector, "cpu_mean_max") == pytest.approx(4.5)
    assert feature(vector, "cpu_mean_min") == pytest.approx(-5.0)
    assert feature(vector, "cpu_mean_ratio") == pytest.approx(1.0)  # |4.5|와 |-5|는 3을 넘는다
    assert feature(vector, "cpu_max_max") == pytest.approx(9.0)
    assert feature(vector, "cpu_std_min") == pytest.approx(0.0)
    assert feature(vector, "cpu_slope_max") == pytest.approx(1.0)
    assert feature(vector, "cpu_present") == 1
    assert feature(vector, "mem_present") == 0
    assert feature(vector, "mem_mean_max") == 0


def test_extract_window_ignores_missing_values():
    times = np.arange(4)
    values = np.column_stack([[np.nan, np.nan, 2.0, 4.0], [np.nan] * 4])
    vector = extract_window(times, values, ["cpu", "mem"])

    assert feature(vector, "cpu_mean_max") == pytest.approx(3.0)
    assert feature(vector, "cpu_slope_max") == pytest.approx(2.0)
    assert feature(vector, "mem_present") == 0
    assert np.isfinite(vector).all()


def test_all_window_lengths_share_the_same_evaluation_times_and_labels():
    case = make_case(random_data())
    tables = [case_features(case, window) for window in WINDOWS]

    first = tables[0]
    assert first["window_end"].iloc[0] == 1000 + 240
    assert (first["window_end"].diff().dropna() == 5).all()
    for table in tables[1:]:
        pd.testing.assert_series_equal(table["window_end"], first["window_end"])
        pd.testing.assert_series_equal(table["label"], first["label"])


def test_labels_follow_the_injection_time():
    table = case_features(make_case(random_data(), inject_time=1600), 10)
    label = table.set_index("window_end")["label"]

    assert (label[1595], label[1600], label[1715], label[1720]) == (0, -1, -1, 1)


def test_features_do_not_use_the_future():
    data = random_data()
    changed = data.copy()
    changed.loc[changed.index > 1500] = 1e9

    for window in WINDOWS:
        before = case_features(make_case(data), window)
        after = case_features(make_case(changed), window)
        past = before["window_end"] <= 1500
        pd.testing.assert_frame_equal(before[past], after[past])


def test_features_do_not_depend_on_the_injection_time():
    data = random_data()
    early = case_features(make_case(data, inject_time=1400), 30)
    late = case_features(make_case(data, inject_time=1700), 30)

    pd.testing.assert_frame_equal(early[FEATURE_COLUMNS], late[FEATURE_COLUMNS])
