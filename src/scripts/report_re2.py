"""RE2 확인 평가 요약: 시드 평균 비율을 전체, SOCKET 제외, 장애 유형별, 시스템별로 만든다.

실행: python -m scripts.report_re2
결과: results/re2_summary.csv, results/re2_common_delay.csv

RE1과 케이스 수가 달라 건수와 함께 비율(%)을 적는다. 탐지 지연은 초 단위다.
"""

import pandas as pd

from scripts.report_main import common_delays, summarize_seeds
from scripts.run_main import KEY, conditions
from scripts.run_re2 import CASES
from scripts.run_validation import RESULTS

LIMIT_SECONDS = 360  # RE1의 주입 후 길이(짧은 쪽)
UNSEEN_FAULT = "socket"


def within_limit(cases: pd.DataFrame) -> pd.DataFrame:
    """LIMIT_SECONDS보다 늦은 탐지를 놓침으로 바꾼다."""
    late = cases["delay"] > LIMIT_SECONDS
    return cases.assign(
        status=cases["status"].mask(late, "missed"), delay=cases["delay"].mask(late)
    )


def subsets(cases: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """보고할 케이스 묶음: 전체, SOCKET 제외, 장애 유형별."""
    parts = {"all": cases, f"without_{UNSEEN_FAULT}": cases[cases["fault_type"] != UNSEEN_FAULT]}
    parts.update(dict(tuple(cases.groupby("fault_type"))))
    return parts


def rates(cases: pd.DataFrame) -> pd.DataFrame:
    """묶음과 시스템마다 건수 요약에 비율(%)과 360초 안 놓침 비율을 붙인다."""
    tables = []
    for name, part in subsets(cases).items():
        table = summarize_seeds(part)
        limited = summarize_seeds(within_limit(part))
        sizes = part.drop_duplicates("case_id").groupby("system").size()
        sizes["all"] = sizes.sum()
        size = table["system"].map(sizes)
        table = table.assign(
            subset=name,
            cases=size,
            pre_alarm_rate=100 * table["pre_alarm_mean"] / size,
            missed_rate=100 * table["missed_mean"] / size,
            missed_rate_360=100 * limited["missed_mean"] / size,
        )
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """모든 조합이 끝났는지 확인하고 표를 저장한다."""
    cases = pd.read_csv(CASES)
    missing = set(conditions()) - set(cases[KEY].itertuples(index=False, name=None))
    if missing:
        raise SystemExit(f"{len(missing)}개 조합이 남았다. scripts.run_re2를 먼저 끝낸다.")

    summary = rates(cases)
    common = common_delays(cases)
    summary.to_csv(RESULTS / "re2_summary.csv", index=False)
    common.to_csv(RESULTS / "re2_common_delay.csv", index=False)

    columns = [
        "model",
        "fault_cases",
        "pre_alarm_rate",
        "missed_rate",
        "missed_rate_360",
        "median_delay_mean",
    ]
    for (subset, system), part in summary.groupby(["subset", "system"], sort=False):
        print(f"\n== {subset} / {system} ({part['cases'].iloc[0]}케이스)")
        print(part[columns].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
