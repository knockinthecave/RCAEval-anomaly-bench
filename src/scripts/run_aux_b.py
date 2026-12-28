"""보조 분석 B: 학습 데이터의 사전 경보 허용치를 5, 10, 20%로 바꿔 본다.

실행: python -m scripts.run_aux_b  (주 실험과 학습량이 같다)
결과: results/aux_b_cases.csv → 요약과 검산은 python -m scripts.report_aux_b

주 실험과 같은 조합·시드로 학습하고, 한 번 학습한 모델에 세 임계값을 함께 적용한다.
중간에 멈추면 다시 실행할 때 끝난 조합은 건너뛴다.
"""

from pathlib import Path

import pandas as pd

from dataset.features import add_labels, table_path
from evaluation.metrics import evaluate, fit_threshold
from evaluation.splits import oldest_within_fault
from evaluation.threshold import train_and_peaks
from scripts.run_main import KEY, LABEL_DELAY, SEEDS, conditions, training_table
from scripts.run_validation import FEATURES, RESULTS

MAX_RATES = (0.05, 0.10, 0.20)
CASES = RESULTS / "aux_b_cases.csv"


def run(table: pd.DataFrame, path: Path, seeds: range = SEEDS) -> None:
    """모든 조합을 세 허용치로 평가해 케이스 판정을 path에 이어 쓴다."""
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
        score, peaks = train_and_peaks(training_table(train, fault_cases, seed), name, seed)
        scores = score(test)
        frames = []
        for rate in MAX_RATES:
            threshold = fit_threshold(peaks, rate)
            frames.append(
                evaluate(test, scores, threshold).assign(
                    model=name,
                    fault_cases=fault_cases,
                    seed=seed,
                    threshold=threshold,
                    max_rate=rate,
                )
            )
        # 조합 하나의 세 허용치를 한 번에 써서, 일부만 남는 일이 없게 한다.
        pd.concat(frames).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(name, f"사례={fault_cases}", f"seed={seed}", "완료", flush=True)


def main() -> None:
    """피처 테이블을 읽어 보조 분석 B를 돌린다."""
    RESULTS.mkdir(exist_ok=True)
    run(pd.read_parquet(table_path(FEATURES)), CASES)


if __name__ == "__main__":
    main()
