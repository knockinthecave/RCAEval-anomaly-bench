"""검증 구간 점검: 서비스 단위 경보에서 놓침이 지나치게 많지 않은지 확인한다.

실행: python -m scripts.run_validation
결과: results/validation.csv, results/validation_cases.csv

학습 300케이스 안에서 오래된 15(그룹마다)로 학습하고 최신 5로 확인한다.
테스트 75케이스는 읽은 직후 버려 점수를 만들지 않는다.
"""

from pathlib import Path

import pandas as pd

from dataset.features import add_labels, table_path
from evaluation.metrics import common_delay, evaluate, summarize
from evaluation.splits import VALIDATION_TRAIN_SHARE, oldest_within_fault
from evaluation.threshold import train_and_threshold
from models.detectors import MODELS

LABEL_DELAY = 120  # D를 정하기 전의 점검값. §6의 비교 기준과 같다.
SEED = 0
SUPERVISED = ("random_forest", "xgboost")
NORMAL_ONLY = ("zscore", "isolation_forest")
FEATURES = Path("data/features")
RESULTS = Path("results")


def validation_split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """테스트 케이스를 버리고 남은 학습 케이스를 (학습, 검증)으로 나눈다."""
    development = table[oldest_within_fault(table)].reset_index(drop=True)
    older = oldest_within_fault(development, VALIDATION_TRAIN_SHARE)
    return development[older].reset_index(drop=True), development[~older].reset_index(drop=True)


def main() -> None:
    """네 모델을 검증 구간에서 평가해 전체와 시스템별 요약을 저장한다."""
    train, validation = validation_split(pd.read_parquet(table_path(FEATURES)))
    train = add_labels(train, LABEL_DELAY)

    rows, per_case = [], {}
    for name in MODELS:
        score, threshold = train_and_threshold(train, name, SEED)
        outcomes = evaluate(validation, score(validation), threshold)
        per_case[name] = outcomes
        for system, part in [("all", outcomes), *outcomes.groupby("system")]:
            key = {"model": name, "system": system, "label_delay": LABEL_DELAY, "seed": SEED}
            rows.append({**key, **summarize(part), "threshold": threshold})
        print(name, "완료", flush=True)

    summary = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "validation.csv", index=False)
    cases = pd.concat(frame.assign(model=name) for name, frame in per_case.items())
    cases.to_csv(RESULTS / "validation_cases.csv", index=False)

    print(summary.to_string(index=False))
    print("\n두 모델이 모두 탐지한 케이스의 지연 중앙값")
    for first in SUPERVISED:
        for second in NORMAL_ONLY:
            print(first, "vs", second, common_delay(per_case[first], per_case[second]))


if __name__ == "__main__":
    main()
