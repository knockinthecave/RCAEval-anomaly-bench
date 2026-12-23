"""주 실험: 오래된 케이스로 학습하고 최신 케이스로 테스트한다.

실행: python -m scripts.run_experiment  (약 30분)
결과: results/time_split.csv, results/time_split_cases.csv

실험 방식:
  time    세 시스템의 과거를 합쳐 모델 하나를 만들고, 각 시스템의 최신 케이스로 테스트
  unseen  두 시스템의 과거로 학습하고, 나머지 한 시스템의 최신 케이스로 테스트
  strict  전체를 시간순으로 앞 80% 학습 (뒤 20%는 전부 DISK 장애)
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.features import LABEL_DELAY, table_path
from dataset.preprocess import CLIP, SENSITIVITY_CLIPS
from evaluation.metrics import (
    FIXED_SIGMA,
    evaluate,
    fit_threshold,
    pre_injection_peaks,
)
from evaluation.splits import INNER_FOLDS, case_folds, oldest_overall, oldest_within_fault
from models.detectors import MODELS

WINDOW = 60
SEEDS = range(10)
SHORT_LABEL_DELAY = 30
SUPERVISED = ("random_forest", "xgboost")
FEATURES = Path("data/features")
RESULTS = Path("results")


def relabel(train: pd.DataFrame, label_delay: int) -> pd.DataFrame:
    """학습에서 빼는 장애 초반 길이를 바꿔 라벨을 다시 붙인다."""
    since = train["window_end"] - train["inject_time"]
    label = np.where(since < 0, 0, np.where(since >= label_delay, 1, -1))
    return train.assign(label=label)


def splits(table: pd.DataFrame) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """(실험 방식, 학습 행, 테스트 행)을 차례로 돌려준다."""
    old = oldest_within_fault(table)
    yield "time", old, ~old
    for target in table["system"].unique():
        is_target = (table["system"] == target).to_numpy()
        yield "unseen", old & ~is_target, ~old & is_target
    strict = oldest_overall(table)
    yield "strict", strict, ~strict


def train_and_threshold(train: pd.DataFrame, name: str, seed: int):
    """학습하고, 학습에 쓰지 않은 케이스의 점수로 임계값을 정한다."""
    fit = MODELS[name]
    score = fit(train, seed)
    if name == "zscore":  # 학습이 없으므로 그대로 검증 점수가 된다
        oof = score(train)
    else:
        oof = np.full(len(train), np.nan)
        for held in case_folds(train, INNER_FOLDS, seed):
            oof[held] = fit(train[~held], seed)(train[held])
    return score, fit_threshold(pre_injection_peaks(train, oof))


def per_system(test: pd.DataFrame, scores: np.ndarray, threshold: float):
    """테스트 케이스를 시스템별로 나눠 지표와 케이스 결과를 돌려준다."""
    for system, part in test.groupby("system", sort=False):
        part_scores = scores[part.index]
        metrics, outcomes = evaluate(part.reset_index(drop=True), part_scores, threshold)
        frame = pd.DataFrame(outcomes)
        status = frame["status"].value_counts()
        summary = {
            "cases": len(frame),
            "detected": int(status.get("detected", 0)),
            "missed": int(status.get("missed", 0)),
            "pre_alarm": int(status.get("pre_alarm", 0)),
            "median_delay": frame["delay"].astype("float64").median(),
            "threshold": threshold,
            **metrics,
        }
        yield system, summary, frame


def main() -> None:
    """상한·실험 방식·모델·시드를 모두 돌려 결과를 CSV로 저장한다."""
    rows, per_case = [], []
    for clip in (CLIP, *SENSITIVITY_CLIPS):
        table = pd.read_parquet(table_path(FEATURES, WINDOW, clip))
        for protocol, train_mask, test_mask in splits(table):
            test = table[test_mask].reset_index(drop=True)
            for name in MODELS:
                delays = [LABEL_DELAY]
                if name in SUPERVISED:
                    delays.append(SHORT_LABEL_DELAY)
                for delay in delays:
                    train = relabel(table[train_mask].reset_index(drop=True), delay)
                    for seed in [0] if name == "zscore" else SEEDS:
                        score, threshold = train_and_threshold(train, name, seed)
                        scores = score(test)
                        rules = {"calibrated": threshold}
                        if name == "zscore":
                            rules["fixed_3sigma"] = FIXED_SIGMA
                        for rule, value in rules.items():
                            for system, summary, frame in per_system(test, scores, value):
                                key = {
                                    "protocol": protocol,
                                    "system": system,
                                    "model": name,
                                    "rule": rule,
                                    "clip": int(clip),
                                    "label_delay": delay,
                                    "seed": seed,
                                }
                                rows.append({**key, **summary})
                                if clip == CLIP and rule == "calibrated":
                                    per_case.append(frame.assign(**key))
            print(int(clip), protocol, "완료", flush=True)

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "time_split.csv", index=False)
    pd.concat(per_case).to_csv(RESULTS / "time_split_cases.csv", index=False)


if __name__ == "__main__":
    main()
