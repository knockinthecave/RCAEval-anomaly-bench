"""주 실험: 학습에 쓰는 장애 사례 수를 바꿔 가며 테스트 75케이스를 평가한다.

실행: python -m scripts.run_main  (몇 시간 걸린다)
결과: results/main_cases.csv → 요약과 그래프는 python -m scripts.report_main

중간에 멈추면 다시 실행할 때 끝난 조합은 건너뛴다.
코드나 피처를 바꿨다면 results/main_cases.csv를 지우고 실행한다.
"""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from dataset.features import add_labels, table_path
from evaluation.metrics import evaluate
from evaluation.sampling import keep_fault_windows, sample_fault_cases
from evaluation.splits import oldest_within_fault
from evaluation.threshold import train_and_threshold
from scripts.run_validation import FEATURES, RESULTS, SUPERVISED

LABEL_DELAY = 120  # §6에서 정한 D
SEEDS = range(10)
PER_GROUP = {15: 1, 30: 2, 75: 5, 150: 10, 300: 20}  # 총 장애 사례 수: 그룹마다 뽑는 수
CASES = RESULTS / "main_cases.csv"
KEY = ["model", "fault_cases", "seed"]


def conditions(seeds: range = SEEDS) -> Iterator[tuple[str, int, int]]:
    """(모델, 총 장애 사례 수, 시드)를 차례로 돌려준다. z-score는 무작위가 없어 한 번만."""
    yield "zscore", 0, 0
    for seed in seeds:
        yield "isolation_forest", 0, seed
    for name in SUPERVISED:
        for fault_cases in PER_GROUP:
            for seed in seeds:
                yield name, fault_cases, seed


def training_table(train: pd.DataFrame, fault_cases: int, seed: int) -> pd.DataFrame:
    """총 fault_cases건의 장애 사례만 장애로 남긴 학습 테이블. 0이면 그대로 둔다."""
    if not fault_cases:
        return train
    return keep_fault_windows(train, sample_fault_cases(train, PER_GROUP[fault_cases], seed))


def run(table: pd.DataFrame, path: Path, seeds: range = SEEDS) -> None:
    """모든 조합을 평가해 케이스 판정을 path에 이어 쓴다."""
    old = oldest_within_fault(table)
    train = add_labels(table[old].reset_index(drop=True), LABEL_DELAY)
    test = table[~old].reset_index(drop=True)

    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
        print(f"끝난 조합 {len(done)}개를 건너뛴다", flush=True)

    for name, fault_cases, seed in conditions(seeds):
        if (name, fault_cases, seed) in done:
            continue
        score, threshold = train_and_threshold(training_table(train, fault_cases, seed), name, seed)
        outcomes = evaluate(test, score(test), threshold)
        outcomes = outcomes.assign(
            model=name, fault_cases=fault_cases, seed=seed, threshold=threshold
        )
        outcomes.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(name, f"사례={fault_cases}", f"seed={seed}", "완료", flush=True)


def main() -> None:
    """피처 테이블을 읽어 주 실험을 돌린다."""
    RESULTS.mkdir(exist_ok=True)
    run(pd.read_parquet(table_path(FEATURES)), CASES)


if __name__ == "__main__":
    main()
