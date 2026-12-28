"""보조 분석 A: 장애 사례 수마다 D(학습에서 빼는 장애 초반)를 바꿔 본다.

실행: python -m scripts.run_aux_a
결과: results/aux_a_cases.csv → 요약은 python -m scripts.report_aux_a

D=0, 30, 60초만 돌린다. D=120초는 주 실험 결과를 그대로 쓴다.
장애 사례와 시드는 주 실험과 같다. 중간에 멈추면 다시 실행할 때 끝난 조합은 건너뛴다.
"""

from pathlib import Path

import pandas as pd

from dataset.features import add_labels, table_path
from evaluation.metrics import evaluate
from evaluation.splits import oldest_within_fault
from evaluation.threshold import train_and_threshold
from scripts.run_main import LABEL_DELAY, SEEDS, conditions, training_table
from scripts.run_validation import FEATURES, RESULTS, SUPERVISED

DELAYS = (0, 30, 60)  # 주 실험의 120초를 뺀 후보
CASES = RESULTS / "aux_a_cases.csv"
KEY = ["model", "fault_cases", "label_delay", "seed"]


def combinations(seeds: range = SEEDS) -> list[tuple[str, int, int, int]]:
    """(모델, 장애 사례 수, D, 시드). 정상 전용 모델은 D의 영향이 없어 뺀다."""
    assert LABEL_DELAY not in DELAYS
    return [
        (name, fault_cases, delay, seed)
        for name, fault_cases, seed in conditions(seeds)
        if name in SUPERVISED
        for delay in DELAYS
    ]


def run(table: pd.DataFrame, path: Path, seeds: range = SEEDS) -> None:
    """모든 조합을 평가해 케이스 판정을 path에 이어 쓴다."""
    old = oldest_within_fault(table)
    train = table[old].reset_index(drop=True)
    test = table[~old].reset_index(drop=True)
    labelled = {delay: add_labels(train, delay) for delay in DELAYS}

    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
        print(f"끝난 조합 {len(done)}개를 건너뛴다", flush=True)

    for name, fault_cases, delay, seed in combinations(seeds):
        if (name, fault_cases, delay, seed) in done:
            continue
        selected = training_table(labelled[delay], fault_cases, seed)
        score, threshold = train_and_threshold(selected, name, seed)
        outcomes = evaluate(test, score(test), threshold).assign(
            model=name, fault_cases=fault_cases, label_delay=delay, seed=seed, threshold=threshold
        )
        outcomes.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(name, f"사례={fault_cases}", f"D={delay}", f"seed={seed}", "완료", flush=True)


def main() -> None:
    """피처 테이블을 읽어 보조 분석 A를 돌린다."""
    RESULTS.mkdir(exist_ok=True)
    run(pd.read_parquet(table_path(FEATURES)), CASES)


if __name__ == "__main__":
    main()
