"""모델과 분할 테스트: 시간순 분할, 검증 분할, 임계값 분할, 모델 동작을 확인한다."""

import numpy as np
import pandas as pd
import pytest

from dataset.features import FEATURE_COLUMNS, add_labels
from evaluation.metrics import evaluate
from evaluation.splits import case_folds, oldest_within_fault
from evaluation.threshold import train_and_threshold
from models.detectors import MODELS
from scripts.run_validation import validation_split


def toy_table() -> pd.DataFrame:
    """(시스템 3 × 장애 유형 2)마다 25케이스. 주입 후 장애 서비스의 피처 값이 뛴다."""
    rng = np.random.default_rng(0)
    frames = []
    for i in range(150):
        ends = np.arange(0, 400, 10)
        for service in ("a", "b"):
            values = rng.random((len(ends), len(FEATURE_COLUMNS)))
            if service == "a":
                values[ends >= 200, :] += 10.0
            meta = pd.DataFrame(
                {
                    "case_id": f"case{i:03d}",
                    "system": ["ob", "ss", "tt"][i % 3],
                    "fault_type": f"fault{i % 2}",
                    "inject_time": 1000 * i + 200,
                    "service": service,
                    "injected": service == "a",
                    "window_end": 1000 * i + ends,
                }
            )
            frames.append(pd.concat([meta, pd.DataFrame(values, columns=FEATURE_COLUMNS)], axis=1))
    return pd.concat(frames, ignore_index=True)


def cases(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop_duplicates("case_id")


def test_time_split_takes_the_newest_5_of_every_group_as_test():
    table = toy_table()
    train = oldest_within_fault(table)

    for _, group in table.assign(train=train).groupby(["system", "fault_type"]):
        times = cases(group)
        assert (times["train"].sum(), (~times["train"]).sum()) == (20, 5)
        assert (
            times.loc[times["train"], "inject_time"].max()
            < times.loc[~times["train"], "inject_time"].min()
        )


def test_validation_split_never_touches_test_cases():
    table = toy_table()
    train, validation = validation_split(table)
    test_ids = set(table.loc[~oldest_within_fault(table), "case_id"])

    assert (len(cases(train)), len(cases(validation))) == (90, 30)
    assert not set(train["case_id"]) & set(validation["case_id"])
    assert not (set(train["case_id"]) | set(validation["case_id"])) & test_ids


def test_threshold_folds_hold_out_every_case_once():
    table = toy_table()
    assert (np.sum(case_folds(table, 4, seed=1), axis=0) == 1).all()


@pytest.mark.parametrize("name", list(MODELS))
def test_models_detect_an_obvious_shift(name):
    train, validation = validation_split(toy_table())
    score, threshold = train_and_threshold(add_labels(train, 0), name, seed=0)
    outcomes = evaluate(validation, score(validation), threshold)

    assert (outcomes["status"] == "detected").mean() >= 0.7


def test_isolation_forest_is_trained_without_fault_windows():
    table = add_labels(toy_table(), 0)
    changed = table.copy()
    changed.loc[changed["label"] == 1, FEATURE_COLUMNS] += 100.0
    fit = MODELS["isolation_forest"]

    np.testing.assert_array_equal(fit(table, 0)(table), fit(changed, 0)(table))
