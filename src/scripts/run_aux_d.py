"""보조 분석 D: 한 서비스의 장애를 배우지 않은 지도 모델이 그 서비스의 장애를 잡는지 본다.

실행: python -m scripts.run_aux_d
결과: results/aux_d_cases.csv → 요약은 python -m scripts.report_aux_d

테스트 케이스가 있는 서비스를 하나씩 골라, 그 서비스에 장애를 주입한 학습 케이스의
장애 윈도우만 뺀다. 정상 윈도우는 그대로 두고, 그 서비스의 테스트 케이스만 평가한다.
중간에 멈추면 다시 실행할 때 끝난 조합은 건너뛴다.
"""

from pathlib import Path

import pandas as pd

from dataset.features import add_labels, table_path
from evaluation.metrics import evaluate
from evaluation.sampling import keep_fault_windows
from evaluation.splits import oldest_within_fault
from evaluation.threshold import train_and_threshold
from scripts.run_main import LABEL_DELAY, SEEDS
from scripts.run_validation import FEATURES, RESULTS, SUPERVISED

CASES = RESULTS / "aux_d_cases.csv"
KEY = ["model", "excluded", "seed"]


def injected_services(table: pd.DataFrame) -> pd.Series:
    """케이스마다 장애를 주입한 "시스템/서비스"."""
    rows = table[table["injected"]].drop_duplicates("case_id")
    return pd.Series((rows["system"] + "/" + rows["service"]).to_numpy(), index=rows["case_id"])


def run(table: pd.DataFrame, path: Path, seeds: range = SEEDS) -> None:
    """모델 × 제외 서비스 × 시드를 평가해 케이스 판정을 path에 이어 쓴다."""
    old = oldest_within_fault(table)
    train = add_labels(table[old].reset_index(drop=True), LABEL_DELAY)
    test = table[~old].reset_index(drop=True)
    train_services, test_services = injected_services(train), injected_services(test)

    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
        print(f"끝난 조합 {len(done)}개를 건너뛴다", flush=True)

    for name in SUPERVISED:
        for excluded in sorted(test_services.unique()):
            others = set(train_services[train_services != excluded].index)
            selected = keep_fault_windows(train, others)
            target = test["case_id"].isin(test_services[test_services == excluded].index)
            part = test[target].reset_index(drop=True)
            for seed in seeds:
                if (name, excluded, seed) in done:
                    continue
                score, threshold = train_and_threshold(selected, name, seed)
                outcomes = evaluate(part, score(part), threshold).assign(
                    model=name, excluded=excluded, seed=seed, threshold=threshold
                )
                outcomes.to_csv(path, mode="a", header=not path.exists(), index=False)
                print(name, excluded, f"seed={seed}", "완료", flush=True)


def main() -> None:
    """피처 테이블을 읽어 보조 분석 D를 돌린다."""
    RESULTS.mkdir(exist_ok=True)
    run(pd.read_parquet(table_path(FEATURES)), CASES)


if __name__ == "__main__":
    main()
