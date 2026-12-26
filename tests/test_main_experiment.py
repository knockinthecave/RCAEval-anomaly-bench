"""주 실험 테스트: 장애 사례 뽑기, 정상 윈도우 고정, 조합, 요약을 확인한다."""

import numpy as np
import pandas as pd
import pytest
from test_models import toy_table

from dataset.features import add_labels
from evaluation.sampling import keep_fault_windows, sample_fault_cases
from evaluation.splits import oldest_within_fault
from scripts import report_main, run_main


def train_table() -> pd.DataFrame:
    table = toy_table()
    return add_labels(table[oldest_within_fault(table)].reset_index(drop=True), 120)


def test_sampling_takes_the_same_number_from_every_group_and_is_nested():
    train = train_table()
    few = sample_fault_cases(train, 2, seed=3)
    many = sample_fault_cases(train, 5, seed=3)
    picked = train[train["case_id"].isin(few)].drop_duplicates("case_id")

    assert picked.groupby(["system", "fault_type"]).size().tolist() == [2] * 6
    assert few < many
    assert few != sample_fault_cases(train, 2, seed=4)


def test_sampling_more_than_a_group_has_fails():
    with pytest.raises(ValueError):
        sample_fault_cases(train_table(), 21, seed=0)


def test_normal_windows_do_not_depend_on_the_fault_cases():
    train = train_table()
    chosen = sample_fault_cases(train, 1, seed=0)
    selected = keep_fault_windows(train, chosen)

    pd.testing.assert_series_equal(selected["label"] == 0, train["label"] == 0)
    assert set(selected.loc[selected["label"] == 1, "case_id"]) == chosen


def test_there_are_111_conditions():
    conditions = list(run_main.conditions())

    assert len(conditions) == len(set(conditions)) == 1 + 10 + 2 * 5 * 10


def test_run_resumes_and_report_covers_every_system(tmp_path, monkeypatch):
    monkeypatch.setattr(run_main, "PER_GROUP", {6: 1})
    path = tmp_path / "cases.csv"
    run_main.run(toy_table(), path, seeds=range(2))
    first = pd.read_csv(path)
    run_main.run(toy_table(), path, seeds=range(2))  # 모두 끝났으므로 더 쓰지 않는다

    assert len(pd.read_csv(path)) == len(first) == 7 * 30  # 조합 7개 × 테스트 30케이스
    summary = report_main.summarize_seeds(first)
    assert set(summary["system"]) == {"all", "ob", "ss", "tt"}
    common = report_main.common_delays(first)
    assert set(common["against"]) == {"zscore", "isolation_forest"}
    assert np.isfinite(common.loc[common["system"] == "all", "common_cases"]).all()
