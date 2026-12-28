"""데이터 읽기와 전처리 테스트: 정리 규칙, 정규화, 미래 값 누수가 없는지 확인한다."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dataset.loader import (
    RE2_METRIC_FILE,
    iter_case_dirs,
    iter_re2_case_dirs,
    load_case,
    metric_kind,
)
from dataset.preprocess import BASELINE_SECONDS, CLIP, normalize

DATA_ROOT = Path(__file__).parents[1] / "data"


def write_case(root: Path, system: str, name: str, csv: str, repetition: int = 1) -> Path:
    directory = root / name / str(repetition)
    directory.mkdir(parents=True)
    filename = "data.csv" if system == "ob" else "simple_data.csv"
    (directory / filename).write_text(csv)
    (directory / "inject_time.txt").write_text("1002\n")
    return directory


def frame(**columns) -> pd.DataFrame:
    length = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.Index(np.arange(length), name="time"))


@pytest.mark.parametrize(
    ("column", "kind"),
    [
        ("adservice_cpu", "cpu"),
        ("carts-db_mem", "mem"),
        ("frontend_load", "workload"),
        ("frontend_workload", "workload"),
        ("frontend_latency", "latency"),
        ("ts-auth-service_latency-50", "latency"),
        ("ts-auth-service_latency-90", "latency"),
        ("orders_error", "error"),
    ],
)
def test_metric_kind(column, kind):
    assert metric_kind(column) == kind


def test_metric_kind_rejects_unknown_suffix():
    with pytest.raises(ValueError):
        metric_kind("adservice_disk")


def test_load_case_applies_cleaning_rules(tmp_path):
    csv = "time,a_cpu,time,a_error\n1000,1,1000,\n,9,,9\n1001,,1001,2\n1002,3,1002,\n"
    case = load_case(write_case(tmp_path, "ob", "adservice_cpu", csv), "ob")

    assert list(case.data.index) == [1000, 1001, 1002]
    assert list(case.data.columns) == ["a_cpu", "a_error"]
    assert case.data["a_cpu"].tolist() == [1, 1, 3]
    assert np.isnan(case.data["a_error"].iloc[0])  # 미래 값으로 채우지 않는다
    assert case.data["a_error"].tolist()[1:] == [2, 2]
    assert (case.case_id, case.service, case.fault_type, case.repetition) == (
        "ob/adservice_cpu/1",
        "adservice",
        "cpu",
        1,
    )


def test_load_case_drops_foreign_columns_only_in_the_contaminated_case(tmp_path):
    csv = "time,adservice_cpu,carts_load\n1000,1,5\n1001,1,5\n1002,1,5\n"
    bad = load_case(write_case(tmp_path, "ob", "productcatalogservice_cpu", csv, 3), "ob")
    assert list(bad.data.columns) == ["adservice_cpu"]

    other = write_case(tmp_path / "x", "ob", "adservice_cpu", csv)
    assert "carts_load" in load_case(other, "ob").data.columns


def test_normalize_floors_and_clip():
    n = BASELINE_SECONDS + 3
    base = [0.0] * BASELINE_SECONDS
    data = frame(
        a_error=base + [2.0, 10.0, 74.0],
        a_workload=base + [2.0, 10.0, 74.0],
        a_cpu=[100.0] * BASELINE_SECONDS + [110.0, 100.0, -1000.0],
    )
    z = normalize(data)

    assert len(z) == n
    assert z["a_error"].tolist()[-3:] == [2.0, 10.0, CLIP]
    assert z["a_workload"].tolist()[-3:] == [2.0, 10.0, CLIP]
    assert z["a_cpu"].iloc[-3] == pytest.approx(10 / (5 + 1e-6))
    assert z["a_cpu"].iloc[-1] == -CLIP


def test_normalize_drops_columns_without_baseline_values():
    data = frame(
        a_cpu=[1.0] * (BASELINE_SECONDS + 1),
        b_cpu=[np.nan] * BASELINE_SECONDS + [5.0],
    )
    assert list(normalize(data).columns) == ["a_cpu"]


def test_normalize_reads_error_before_its_first_record_as_zero():
    n = BASELINE_SECONDS
    data = frame(a_error=[np.nan] * (n + 1) + [2.0], a_cpu=[1.0] * (n + 2))
    z = normalize(data)

    assert z["a_error"].tolist()[-2:] == [0.0, 2.0]
    assert (z["a_error"].iloc[:n] == 0).all()


def test_normalize_does_not_use_the_future():
    rng = np.random.default_rng(0)
    data = frame(a_cpu=rng.random(300), a_error=rng.random(300))
    changed = data.copy()
    changed.iloc[200:] = 1e9

    pd.testing.assert_frame_equal(normalize(data).iloc[:200], normalize(changed).iloc[:200])


@pytest.mark.skipif(not (DATA_ROOT / "re1-ob").exists(), reason="RE1 데이터를 내려받지 않음")
def test_all_re1_cases_load_and_normalize():
    cases = 0
    for system, directory in iter_case_dirs(DATA_ROOT):
        case = load_case(directory, system)
        z = normalize(case.data)
        kinds = {metric_kind(column) for column in z.columns}

        assert case.data.index.is_monotonic_increasing and case.data.index.is_unique, case.case_id
        assert case.inject_time - case.data.index[0] >= 360, case.case_id
        assert kinds == {"cpu", "mem", "latency", "error", "workload"}, case.case_id
        assert np.nanmax(np.abs(z.to_numpy())) <= CLIP, case.case_id
        cases += 1
    assert cases == 375


def test_re2_case_drops_metrics_outside_the_five_kinds(tmp_path):
    directory = tmp_path / "re2-ss" / "RE2-SS" / "carts_socket" / "1"
    directory.mkdir(parents=True)
    (directory / "simple_metrics.csv").write_text(
        "time,carts_cpu,carts_mem,carts_diskio,carts_socket\n10,1,2,3,4\n11,1,2,3,4\n"
    )
    (directory / "inject_time.txt").write_text("11\n")

    [(system, found)] = list(iter_re2_case_dirs(tmp_path))
    case = load_case(found, system, RE2_METRIC_FILE)

    assert case.case_id == "ss/carts_socket/1"
    assert list(case.data.columns) == ["carts_cpu", "carts_mem"]
