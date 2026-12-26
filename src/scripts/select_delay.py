"""D 정하기: Random Forest와 XGBoost마다 검증 구간에서 D를 고른다.

실행: python -m scripts.select_delay
결과: results/delay_selection.csv, results/delay_selection_cases.csv

중간에 멈추면 다시 실행할 때 끝난 조합은 건너뛴다.
코드나 피처를 바꿨다면 results/delay_selection_cases.csv를 지우고 실행한다.
"""

import pandas as pd

from dataset.features import add_labels, table_path
from evaluation.metrics import evaluate
from evaluation.selection import select_delay
from evaluation.threshold import train_and_threshold
from scripts.run_validation import FEATURES, RESULTS, SUPERVISED, validation_split

CANDIDATES = (0, 30, 60, 120)
SEEDS = range(10)
CASES = RESULTS / "delay_selection_cases.csv"
SUMMARY = RESULTS / "delay_selection.csv"
KEY = ["model", "label_delay", "seed"]


def main() -> None:
    """모델 × D × 시드를 모두 평가하고 §6의 규칙으로 D를 고른다."""
    train, validation = validation_split(pd.read_parquet(table_path(FEATURES)))
    RESULTS.mkdir(exist_ok=True)
    done = set()
    if CASES.exists():
        done = set(pd.read_csv(CASES)[KEY].itertuples(index=False, name=None))
        print(f"끝난 조합 {len(done)}개를 건너뛴다", flush=True)

    for name in SUPERVISED:
        for seed in SEEDS:
            for delay in CANDIDATES:
                if (name, delay, seed) in done:
                    continue
                score, threshold = train_and_threshold(add_labels(train, delay), name, seed)
                outcomes = evaluate(validation, score(validation), threshold)
                outcomes = outcomes.assign(
                    model=name, label_delay=delay, seed=seed, threshold=threshold
                )
                outcomes.to_csv(CASES, mode="a", header=not CASES.exists(), index=False)
                print(name, f"D={delay}", f"seed={seed}", "완료", flush=True)

    cases = pd.read_csv(CASES)
    tables = []
    for name in SUPERVISED:
        table, chosen = select_delay(cases[cases["model"] == name])
        tables.append(table.assign(model=name, chosen=table["label_delay"] == chosen))
        print(f"\n{name}: D={chosen}\n{table.to_string(index=False)}")
    pd.concat(tables, ignore_index=True).to_csv(SUMMARY, index=False)


if __name__ == "__main__":
    main()
