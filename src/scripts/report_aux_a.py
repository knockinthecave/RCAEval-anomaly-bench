"""보조 분석 A 요약: (모델, 장애 사례 수)마다 D=0, 30, 60, 120초를 비교한다.

실행: python -m scripts.report_aux_a
결과: results/aux_a_summary.csv
"""

import pandas as pd

from evaluation.selection import select_delay
from scripts.report_main import summarize_seeds
from scripts.run_aux_a import CASES, KEY, combinations
from scripts.run_main import CASES as MAIN_CASES
from scripts.run_main import LABEL_DELAY, RESULTS
from scripts.run_validation import SUPERVISED


def compare_delays(aux: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """D마다 전체 사전 경보·놓침·지연과, 네 D가 모두 탐지한 케이스의 지연을 구한다."""
    reference = main[main["model"].isin(SUPERVISED)].assign(label_delay=LABEL_DELAY)
    reference = reference[reference["seed"].isin(aux["seed"])]
    cases = pd.concat([aux, reference], ignore_index=True)

    tables = []
    for (name, fault_cases), group in cases.groupby(["model", "fault_cases"], sort=False):
        common = select_delay(group)[0][["label_delay", "common_delay", "common_cases"]]
        for delay, part in group.groupby("label_delay"):
            summary = summarize_seeds(part)
            total = summary[summary["system"] == "all"].drop(columns="system")
            tables.append(total.assign(label_delay=delay).merge(common, on="label_delay"))
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """모든 조합이 끝났는지 확인하고 표를 저장한다."""
    aux = pd.read_csv(CASES)
    missing = set(combinations()) - set(aux[KEY].itertuples(index=False, name=None))
    if missing:
        raise SystemExit(f"{len(missing)}개 조합이 남았다. scripts.run_aux_a를 먼저 끝낸다.")

    table = compare_delays(aux, pd.read_csv(MAIN_CASES))
    table.to_csv(RESULTS / "aux_a_summary.csv", index=False)
    columns = ["model", "fault_cases", "label_delay", "pre_alarm_mean", "missed_mean"]
    columns += ["median_delay_mean", "common_delay", "common_cases"]
    print(table[columns].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
