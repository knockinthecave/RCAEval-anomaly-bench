"""RE2 확인 평가: RE1으로 학습한 주 실험 모델과 임계값을 RE2 케이스에 그대로 적용한다.

실행: python -m scripts.run_re2
결과: results/re2_cases.csv → 요약은 python -m scripts.report_re2

모델을 저장해 두지 않아 주 실험과 같은 사례·시드로 다시 학습한다.
임계값이 results/main_cases.csv와 다르면 같은 모델이 아니므로 멈춘다.
중간에 멈추면 다시 실행할 때 끝난 조합은 건너뛴다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dataset.features import add_labels, case_features, table_path
from dataset.loader import RE2_METRIC_FILE, iter_re2_case_dirs, load_case
from evaluation.metrics import evaluate
from evaluation.splits import oldest_within_fault
from evaluation.threshold import train_and_threshold
from scripts.run_main import CASES as MAIN_CASES
from scripts.run_main import KEY, LABEL_DELAY, SEEDS, conditions, training_table
from scripts.run_validation import FEATURES, RESULTS

DATA_ROOT = Path("data")
RE2_TABLE = FEATURES / "re2_service_window_060.parquet"
CASES = RESULTS / "re2_cases.csv"


def build_table(path: Path) -> pd.DataFrame:
    """RE2 피처 테이블을 읽는다. 없으면 만들어 저장한다."""
    if path.exists():
        return pd.read_parquet(path)
    tables = [
        case_features(load_case(directory, system, RE2_METRIC_FILE))
        for system, directory in iter_re2_case_dirs(DATA_ROOT)
    ]
    if not tables:
        raise SystemExit(f"{DATA_ROOT.resolve()}에 RE2 케이스가 없다.")
    table = pd.concat(tables, ignore_index=True)
    table.to_parquet(path, index=False)
    return table


def run(
    table: pd.DataFrame,
    re2: pd.DataFrame,
    main_cases: pd.DataFrame,
    path: Path,
    seeds: range = SEEDS,
) -> None:
    """모든 조합을 RE1으로 학습해 RE2의 케이스 판정을 path에 이어 쓴다."""
    train = add_labels(table[oldest_within_fault(table)].reset_index(drop=True), LABEL_DELAY)
    expected = main_cases.groupby(KEY)["threshold"].first()

    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
        print(f"끝난 조합 {len(done)}개를 건너뛴다", flush=True)

    for name, fault_cases, seed in conditions(seeds):
        if (name, fault_cases, seed) in done:
            continue
        score, threshold = train_and_threshold(training_table(train, fault_cases, seed), name, seed)
        main_threshold = expected[(name, fault_cases, seed)]
        if not np.isclose(threshold, main_threshold, rtol=1e-6, atol=1e-9):
            raise SystemExit(
                f"임계값이 주 실험과 다르다: {name} {fault_cases} {seed} "
                f"{threshold} != {main_threshold}"
            )
        outcomes = evaluate(re2, score(re2), threshold)
        outcomes = outcomes.assign(
            model=name, fault_cases=fault_cases, seed=seed, threshold=threshold
        )
        outcomes.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(name, f"사례={fault_cases}", f"seed={seed}", "완료", flush=True)


def main() -> None:
    """피처 테이블을 준비해 확인 평가를 돌린다."""
    re2 = build_table(RE2_TABLE)
    print(re2.shape, re2.groupby("system")["case_id"].nunique().to_dict(), flush=True)
    run(pd.read_parquet(table_path(FEATURES)), re2, pd.read_csv(MAIN_CASES), CASES)


if __name__ == "__main__":
    main()
