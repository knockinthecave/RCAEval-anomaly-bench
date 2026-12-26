"""추론 시간 측정: 윈도우 하나의 피처 추출과 판정에 걸리는 시간을 잰다.

실행: python -m scripts.measure_latency  (단일 스레드, 결과: results/latency.csv)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.features import extract_window, table_path
from dataset.loader import iter_case_dirs, load_case, metric_kind
from dataset.preprocess import normalize
from evaluation.splits import oldest_within_fault
from models import detectors

WINDOW = 60
CALLS = 200


def median_ms(call) -> float:
    """call(i)를 반복 실행한 시간의 중앙값(ms)."""
    call(0)  # 첫 호출은 준비 운동으로 버린다
    elapsed = []
    for i in range(CALLS):
        start = time.perf_counter()
        call(i)
        elapsed.append(time.perf_counter() - start)
    return 1000 * float(np.median(elapsed))


def main() -> None:
    """시스템마다 추출 시간과 모델별 판정 시간을 재서 저장한다."""
    raise SystemExit("이전 설계(시스템 단위)용이다. 서비스 단위 평가를 구현한 뒤 교체한다.")
    detectors.THREADS = 1
    features = pd.read_parquet(table_path(Path("data/features")))
    directories = dict(reversed(list(iter_case_dirs(Path("data")))))  # 시스템마다 첫 케이스

    train = features[oldest_within_fault(features)]
    scorers = {name: fit(train, 0) for name, fit in detectors.MODELS.items()}

    rows = []
    for system, table in features.groupby("system", sort=False):
        data = normalize(load_case(directories[system], system).data)
        times, values = data.index.to_numpy(), data.to_numpy()
        kinds = [metric_kind(column) for column in data.columns]

        def extract(i, times=times, values=values, kinds=kinds):
            extract_window(times[i : i + WINDOW], values[i : i + WINDOW])

        row = {"system": system, "columns": values.shape[1], "extract_ms": median_ms(extract)}
        table = table.reset_index(drop=True)
        for name, score in scorers.items():
            row[f"{name}_ms"] = median_ms(lambda i, s=score, t=table: s(t.iloc[[i]]))
        rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv("results/latency.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
