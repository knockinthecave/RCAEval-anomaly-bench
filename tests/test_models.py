"""모델과 분할 테스트: 시간순 분할, 처음 보는 시스템 분리, 모델 동작을 확인한다."""

import numpy as np
import pandas as pd
import pytest

from dataset.features import FEATURE_COLUMNS
from evaluation.splits import case_folds, oldest_within_fault
from models.detectors import MODELS
from scripts.run_experiment import per_system, splits, train_and_threshold


def toy_table() -> pd.DataFrame:
    """3개 시스템, 4개 장애 유형의 60케이스. 주입 시점에 피처 값이 뛴다."""
    rng = np.random.default_rng(0)
    frames = []
    for i in range(60):
        ends = np.arange(0, 400, 5)
        label = np.where(ends < 200, 0, np.where(ends >= 320, 1, -1))
        values = rng.random((len(ends), len(FEATURE_COLUMNS)))
        values[ends >= 200, :] += 10.0
        meta = pd.DataFrame(
            {
                "case_id": f"case{i:02d}",
                "system": ["ob", "ss", "tt"][i % 3],
                "fault_type": f"fault{i // 15}",
                "inject_time": 200,
                "window_end": ends,
                "label": label,
                "started": 1000 * i,
            }
        )
        meta["inject_time"] += meta.pop("started")
        meta["window_end"] += 1000 * i
        frames.append(pd.concat([meta, pd.DataFrame(values, columns=FEATURE_COLUMNS)], axis=1))
    return pd.concat(frames, ignore_index=True)


def test_time_split_trains_on_older_cases_of_every_group():
    table = toy_table()
    train = oldest_within_fault(table)

    for _, group in table.assign(train=train).groupby(["system", "fault_type"]):
        times = group.drop_duplicates("case_id")
        assert (
            times.loc[times["train"], "inject_time"].max()
            < times.loc[~times["train"], "inject_time"].min()
        )
    assert not set(table.loc[train, "case_id"]) & set(table.loc[~train, "case_id"])


def test_unseen_protocol_never_trains_on_the_tested_system():
    table = toy_table()
    unseen = [(train, test) for protocol, train, test in splits(table) if protocol == "unseen"]

    assert len(unseen) == 3
    for train, test in unseen:
        assert table.loc[test, "system"].nunique() == 1
        assert not set(table.loc[train, "system"]) & set(table.loc[test, "system"])


def test_threshold_folds_hold_out_every_case_once():
    table = toy_table()
    assert (np.sum(case_folds(table, 4, seed=1), axis=0) == 1).all()


@pytest.mark.parametrize("name", ["isolation_forest", "random_forest", "xgboost"])
def test_models_detect_an_obvious_shift(name):
    table = toy_table()
    train_mask = oldest_within_fault(table)
    train = table[train_mask].reset_index(drop=True)
    test = table[~train_mask].reset_index(drop=True)
    score, threshold = train_and_threshold(train, name, seed=0)

    results = list(per_system(test, score(test), threshold))
    assert sum(summary["cases"] for _, summary, _ in results) == test["case_id"].nunique()
    assert sum(summary["detected"] for _, summary, _ in results) >= 0.7 * test["case_id"].nunique()


def test_isolation_forest_is_trained_without_fault_windows():
    table = toy_table()
    changed = table.copy()
    changed.loc[changed["label"] == 1, FEATURE_COLUMNS] += 100.0
    fit = MODELS["isolation_forest"]

    np.testing.assert_array_equal(fit(table, 0)(table), fit(changed, 0)(table))
