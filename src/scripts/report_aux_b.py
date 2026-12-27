"""보조 분석 B 요약: 10% 결과가 주 실험과 같은지 확인하고 허용치별 표를 만든다.

실행: python -m scripts.report_aux_b
결과: results/aux_b_summary.csv
"""

import numpy as np
import pandas as pd

from scripts.report_main import summarize_seeds
from scripts.run_aux_b import CASES, MAX_RATES
from scripts.run_main import CASES as MAIN_CASES
from scripts.run_main import KEY, RESULTS, conditions

MAIN_RATE = 0.10


def mismatches(aux: pd.DataFrame, main: pd.DataFrame) -> int:
    """10% 허용치의 판정·지연·임계값이 주 실험과 다른 행의 수."""
    both = main.merge(
        aux[aux["max_rate"] == MAIN_RATE],
        on=[*KEY, "case_id"],
        how="outer",
        suffixes=("_main", "_aux"),
    )
    same = (
        (both["status_main"] == both["status_aux"])
        & np.isclose(both["delay_main"], both["delay_aux"], equal_nan=True)
        & np.isclose(both["threshold_main"], both["threshold_aux"])
    )
    return int((~same).sum())


def main() -> None:
    """모든 조합이 끝났는지, 주 실험과 맞는지 확인하고 표를 저장한다."""
    aux = pd.read_csv(CASES)
    missing = set(conditions()) - set(aux[KEY].itertuples(index=False, name=None))
    if missing:
        raise SystemExit(f"{len(missing)}개 조합이 남았다. scripts.run_aux_b를 먼저 끝낸다.")
    different = mismatches(aux, pd.read_csv(MAIN_CASES))
    print(f"10% 허용치에서 주 실험과 다른 행: {different}")
    if different:
        raise SystemExit("주 실험과 일치하지 않는다. 원인을 확인하기 전에는 요약하지 않는다.")

    summary = pd.concat(
        summarize_seeds(aux[aux["max_rate"] == rate]).assign(max_rate=rate) for rate in MAX_RATES
    )
    summary.to_csv(RESULTS / "aux_b_summary.csv", index=False)
    columns = ["max_rate", "model", "fault_cases", "pre_alarm_mean", "missed_mean"]
    total = summary[summary["system"] == "all"]
    print(total[[*columns, "median_delay_mean"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
