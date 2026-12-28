"""보조 분석 D 요약: 서비스를 제외하기 전 결과, 정상 전용 모델과 비교한다.

실행: python -m scripts.report_aux_d
결과: results/aux_d_summary.csv(전체·시스템별), results/aux_d_service.csv(서비스별),
      results/aux_d_common_delay.csv(모두 탐지한 케이스의 지연)
"""

import pandas as pd

from evaluation.metrics import common_delay
from scripts.report_main import summarize_seeds
from scripts.run_aux_d import CASES, KEY
from scripts.run_main import CASES as MAIN_CASES
from scripts.run_main import RESULTS, SEEDS
from scripts.run_validation import NORMAL_ONLY, SUPERVISED

ALL_FAULT_CASES = 300


def combine(unseen: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """제외 후(<모델>_unseen), 제외 전(<모델>), 정상 전용 모델의 판정을 같은 케이스로 모은다."""
    unseen = unseen.assign(model=unseen["model"] + "_unseen", fault_cases=ALL_FAULT_CASES)
    full = main["model"].isin(SUPERVISED) & (main["fault_cases"] == ALL_FAULT_CASES)
    baseline = main[full | main["model"].isin(NORMAL_ONLY)]
    baseline = baseline[baseline["case_id"].isin(unseen["case_id"])]
    baseline = baseline[baseline["seed"].isin(unseen["seed"])]
    return pd.concat([unseen, baseline], ignore_index=True)


def by_service(cases: pd.DataFrame, services: pd.Series) -> pd.DataFrame:
    """서비스마다 테스트 케이스 수와 모델별 평균 놓침·사전 경보 수."""
    cases = cases.assign(
        service=cases["case_id"].map(services),
        missed=cases["status"] == "missed",
        pre_alarm=cases["status"] == "pre_alarm",
    )
    per_seed = cases.groupby(["service", "model", "seed"])[["missed", "pre_alarm"]].sum()
    table = per_seed.groupby(["service", "model"]).mean().reset_index()
    sizes = cases.drop_duplicates("case_id")["service"].value_counts()
    table.insert(1, "test_cases", table["service"].map(sizes))
    return table


def common_delays(cases: pd.DataFrame) -> pd.DataFrame:
    """제외 후 모델과 비교 대상이 모두 탐지한 케이스의 지연을 시드 평균으로 구한다."""
    rows = []
    for name in SUPERVISED:
        unseen = cases[cases["model"] == f"{name}_unseen"]
        for against in (name, *NORMAL_ONLY):
            other = cases[cases["model"] == against]
            for seed, first in unseen.groupby("seed"):
                second = other[other["seed"] == (0 if against == "zscore" else seed)]
                rows.append({"model": name, "against": against, **common_delay(first, second)})
    table = pd.DataFrame(rows).groupby(["model", "against"], sort=False).mean().reset_index()
    return table.rename(columns={"first_delay": "delay", "second_delay": "against_delay"})


def main() -> None:
    """모든 조합이 끝났는지 확인하고 표를 저장한다."""
    unseen = pd.read_csv(CASES)
    services = unseen.drop_duplicates("case_id").set_index("case_id")["excluded"]
    expected = {(m, s, i) for m in SUPERVISED for s in services.unique() for i in SEEDS}
    missing = expected - set(unseen[KEY].itertuples(index=False, name=None))
    main_cases = pd.read_csv(MAIN_CASES)
    every_case = main_cases["case_id"].nunique()
    if missing or len(services) != every_case:
        raise SystemExit(
            f"{len(missing)}개 조합, {every_case - len(services)}개 케이스가 남았다. "
            "scripts.run_aux_d를 먼저 끝낸다."
        )

    cases = combine(unseen, main_cases)
    summary = summarize_seeds(cases)
    service_table = by_service(cases, services)
    common = common_delays(cases)
    summary.to_csv(RESULTS / "aux_d_summary.csv", index=False)
    service_table.to_csv(RESULTS / "aux_d_service.csv", index=False)
    common.to_csv(RESULTS / "aux_d_common_delay.csv", index=False)

    columns = ["model", "pre_alarm_mean", "missed_mean", "missed_min", "missed_max"]
    total = summary[summary["system"] == "all"]
    print(total[[*columns, "median_delay_mean"]].round(1).to_string(index=False))
    print(common.round(1).to_string(index=False))
    missed = service_table.pivot(index=["service", "test_cases"], columns="model", values="missed")
    print(missed.round(1).to_string())


if __name__ == "__main__":
    main()
