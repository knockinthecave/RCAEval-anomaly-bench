"""주 실험 테스트: 장애 사례 뽑기, 정상 윈도우 고정, 조합, 요약을 확인한다."""

import numpy as np
import pandas as pd
import pytest
from test_models import toy_table

from dataset.features import add_labels
from evaluation.sampling import keep_fault_windows, sample_fault_cases
from evaluation.splits import oldest_within_fault
from scripts import (
    report_aux_a,
    report_aux_b,
    report_main,
    report_re2,
    report_threshold,
    run_aux_a,
    run_aux_b,
    run_aux_d,
    run_main,
    run_re2,
)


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


def test_pre_alarm_rates_are_relative_to_the_cases_of_each_system():
    cases = pd.DataFrame(
        {
            "model": "zscore",
            "fault_cases": 0,
            "seed": 0,
            "case_id": ["a", "b", "c", "d"],
            "system": ["ob", "ob", "ss", "ss"],
            "status": ["pre_alarm", "missed", "missed", "missed"],
            "delay": np.nan,
            "system_detected": False,
        }
    )
    rates = report_threshold.pre_alarm_rates(cases).set_index("system")["rate_mean"]

    assert rates.to_dict() == {"all": 25.0, "ob": 50.0, "ss": 0.0}


def test_aux_b_at_ten_percent_matches_the_main_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(run_main, "PER_GROUP", {6: 1})
    run_main.run(toy_table(), tmp_path / "main.csv", seeds=range(1))
    run_aux_b.run(toy_table(), tmp_path / "aux.csv", seeds=range(1))
    main, aux = pd.read_csv(tmp_path / "main.csv"), pd.read_csv(tmp_path / "aux.csv")

    assert len(aux) == 3 * len(main)
    assert report_aux_b.mismatches(aux, main) == 0
    thresholds = aux.groupby(["model", "max_rate"])["threshold"].first().unstack()
    assert (thresholds[0.05] >= thresholds[0.10]).all()
    assert (thresholds[0.10] >= thresholds[0.20]).all()


def test_aux_d_removes_only_the_excluded_service_and_keeps_normal_windows(tmp_path, monkeypatch):
    table = toy_table()
    # 케이스를 번갈아 a, b에 장애를 주입한 것으로 바꾼다.
    second = table["case_id"].str[-1].astype(int) % 2 == 1
    table["injected"] = table["service"] == np.where(second, "b", "a")
    seen = []

    def fake(train, name, seed):
        seen.append(train)
        return lambda part: np.zeros(len(part)), 1.0

    monkeypatch.setattr(run_aux_d, "train_and_threshold", fake)
    run_aux_d.run(table, tmp_path / "d.csv", seeds=range(1))
    services = run_aux_d.injected_services(table)
    cases = pd.read_csv(tmp_path / "d.csv")

    excluded = sorted(cases["excluded"].unique())
    assert len(seen) == 2 * len(excluded)
    for name, train in zip(excluded, seen, strict=False):
        faulty = set(train.loc[train["label"] == 1, "case_id"])
        assert faulty and name not in set(services[list(faulty)])
        assert (train["label"] == 0).sum() == (seen[0]["label"] == 0).sum()
    assert (cases["case_id"].map(services) == cases["excluded"]).all()
    assert cases.groupby("model")["case_id"].nunique().tolist() == [30, 30]


def test_aux_a_compares_every_delay_with_the_main_result(tmp_path, monkeypatch):
    monkeypatch.setattr(run_main, "PER_GROUP", {6: 1})
    run_main.run(toy_table(), tmp_path / "main.csv", seeds=range(1))
    run_aux_a.run(toy_table(), tmp_path / "a.csv", seeds=range(1))
    main, aux = pd.read_csv(tmp_path / "main.csv"), pd.read_csv(tmp_path / "a.csv")

    assert len(aux) == 2 * 3 * 30  # 지도 모델 2개 × D 3개 × 테스트 30케이스
    table = report_aux_a.compare_delays(aux, main)
    for _, group in table.groupby("model"):
        assert group["label_delay"].tolist() == [0, 30, 60, 120]


def test_re2_reuses_the_main_thresholds_and_counts_late_detections(tmp_path, monkeypatch):
    monkeypatch.setattr(run_main, "PER_GROUP", {6: 1})
    run_main.run(toy_table(), tmp_path / "main.csv", seeds=range(1))
    main = pd.read_csv(tmp_path / "main.csv")
    run_re2.run(toy_table(), toy_table(), main, tmp_path / "re2.csv", seeds=range(1))
    cases = pd.read_csv(tmp_path / "re2.csv")

    assert (
        cases.groupby("model")["case_id"].nunique().tolist()
        == [toy_table()["case_id"].nunique()] * 4
    )
    late = cases.assign(status="detected", delay=361.0)
    assert (report_re2.within_limit(late)["status"] == "missed").all()
    assert set(report_re2.rates(cases)["subset"]) >= {"all", "without_socket"}

    with pytest.raises(SystemExit):
        changed = main.assign(threshold=main["threshold"] + 1)
        run_re2.run(toy_table(), toy_table(), changed, tmp_path / "other.csv", seeds=range(1))
