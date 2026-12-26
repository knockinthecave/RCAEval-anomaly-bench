"""피처 추출 테스트: 통계 값, 라벨, 그리고 누수가 없는지 확인한다."""

import numpy as np
import pandas as pd
import pytest

from dataset.features import (
    FEATURE_COLUMNS,
    FEATURE_NAMES,
    add_labels,
    case_features,
    extract_window,
    service_values,
    target_services,
)
from dataset.loader import Case

COLUMNS = ["a_cpu", "a_mem", "a_latency-50", "a_latency-90", "a_error", "a_load"]
COLUMNS += ["b_cpu", "b_mem", "c_load", "main_cpu", "main_mem"]


def make_case(data: pd.DataFrame, inject_time: int = 1600, service: str = "a") -> Case:
    return Case("ob", service, "cpu", 2, inject_time, data)


def random_data(length: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.Index(np.arange(1000, 1000 + length), name="time")
    return pd.DataFrame(rng.random((length, len(COLUMNS))), index=index, columns=COLUMNS)


def features_of(table: pd.DataFrame, service: str) -> pd.DataFrame:
    return table.loc[table["service"] == service, ["window_end", *FEATURE_COLUMNS]].reset_index(
        drop=True
    )


def test_there_are_25_features():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == len(FEATURE_COLUMNS) == 25


def test_targets_need_both_cpu_and_memory_and_exclude_main():
    assert target_services(random_data().columns) == ["a", "b"]


def test_latency_90_is_preferred_and_load_counts_as_workload():
    data = random_data(10)
    values = service_values(data, "a")

    np.testing.assert_array_equal(values[:, 2], data["a_latency-90"])
    np.testing.assert_array_equal(values[:, 4], data["a_load"])
    assert np.isnan(service_values(data, "b")[:, 2:]).all()


def test_extract_window_statistics_and_missing_values():
    values = np.full((4, 5), np.nan)
    values[:, 0] = [0.0, 1.0, 2.0, 3.0]
    values[2:, 1] = [2.0, 4.0]
    vector = dict(zip(FEATURE_NAMES, extract_window(np.arange(4), values), strict=True))

    assert vector["cpu_mean"] == pytest.approx(1.5)
    assert vector["cpu_max"] == pytest.approx(3.0)
    assert vector["cpu_min"] == pytest.approx(0.0)
    assert vector["cpu_slope"] == pytest.approx(1.0)
    assert vector["mem_mean"] == pytest.approx(3.0)
    assert vector["mem_slope"] == pytest.approx(2.0)
    assert all(vector[n] == 0 for n in FEATURE_NAMES if n.startswith("latency"))


def test_windows_start_at_180_seconds_every_5_seconds():
    table = case_features(make_case(random_data()))
    ends = features_of(table, "a")["window_end"]

    assert ends.iloc[0] == 1000 + 180
    assert (ends.diff().dropna() == 5).all()


def test_labels_depend_on_the_delay_and_the_injected_service():
    table = case_features(make_case(random_data(), inject_time=1600))
    labels = add_labels(table, 30).set_index(["service", "window_end"])["label"]

    assert [labels["a", t] for t in (1595, 1600, 1625, 1630)] == [0, -1, -1, 1]
    assert [labels["b", t] for t in (1595, 1600, 1630)] == [0, -1, -1]
    assert add_labels(table, 0).set_index(["service", "window_end"])["label"]["a", 1600] == 1


def test_features_do_not_use_the_future():
    data = random_data()
    changed = data.copy()
    changed.loc[changed.index > 1500] = 1e9
    before = case_features(make_case(data))
    after = case_features(make_case(changed))
    past = before["window_end"] <= 1500

    pd.testing.assert_frame_equal(before[past], after[past])


def test_features_do_not_depend_on_the_answer():
    data = random_data()
    first = case_features(make_case(data, inject_time=1400, service="a"))
    second = case_features(make_case(data, inject_time=1700, service="b"))

    pd.testing.assert_frame_equal(first[FEATURE_COLUMNS], second[FEATURE_COLUMNS])


def test_a_service_does_not_see_other_services():
    data = random_data()
    changed = data.copy()
    changed[["b_cpu", "b_mem", "main_cpu"]] *= 1000.0

    pd.testing.assert_frame_equal(
        features_of(case_features(make_case(data)), "a"),
        features_of(case_features(make_case(changed)), "a"),
    )
