"""보조 분석 C: 학습 데이터에서 10%로 정한 선이 테스트에서 실제 몇 %였는지 계산한다.

실행: python -m scripts.report_threshold  (주 실험 결과만 읽고 학습하지 않는다)
결과: results/aux_c_threshold.csv
"""

import pandas as pd

from scripts.report_main import summarize_seeds
from scripts.run_main import CASES, RESULTS


def pre_alarm_rates(cases: pd.DataFrame) -> pd.DataFrame:
    """(모델, 장애 사례 수, 시스템)마다 사전 경보 비율(%)의 평균, 최소, 최대."""
    summary = summarize_seeds(cases)
    one_run = cases[(cases["model"] == "zscore")]
    sizes = one_run["system"].value_counts().to_dict() | {"all": len(one_run)}
    table = summary[["model", "fault_cases", "system"]].copy()
    table["test_cases"] = table["system"].map(sizes)
    for stat in ("mean", "min", "max"):
        table[f"rate_{stat}"] = 100 * summary[f"pre_alarm_{stat}"] / table["test_cases"]
    return table


def main() -> None:
    """비율 표를 저장하고 출력한다."""
    table = pre_alarm_rates(pd.read_csv(CASES))
    table.to_csv(RESULTS / "aux_c_threshold.csv", index=False)
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
