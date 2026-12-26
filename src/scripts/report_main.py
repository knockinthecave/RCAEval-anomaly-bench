"""주 실험 요약: 10번 반복의 평균과 범위, 공통 탐지 케이스의 지연, 그래프를 만든다.

실행: python -m scripts.report_main
결과: results/main_summary.csv, results/main_common_delay.csv, results/main.png
"""

import pandas as pd

from evaluation.metrics import common_delay, summarize
from scripts.run_main import CASES, KEY, RESULTS, conditions
from scripts.run_validation import NORMAL_ONLY, SUPERVISED

VALUES = ("pre_alarm", "missed", "detected", "median_delay", "system_detected")
PANELS = {"pre_alarm": "사전 경보 (건)", "missed": "놓침 (건)", "median_delay": "탐지 지연 (초)"}


def with_all_systems(cases: pd.DataFrame) -> pd.DataFrame:
    """시스템별 행에 전체(all) 행을 더한다."""
    return pd.concat([cases.assign(system="all"), cases], ignore_index=True)


def summarize_seeds(cases: pd.DataFrame) -> pd.DataFrame:
    """(모델, 장애 사례 수, 시스템)마다 시드별 요약의 평균, 최소, 최대를 구한다."""
    groups = with_all_systems(cases).groupby([*KEY, "system"], sort=False)
    per_seed = pd.DataFrame(
        [{**dict(zip([*KEY, "system"], key, strict=True)), **summarize(g)} for key, g in groups]
    )
    table = per_seed.groupby(["model", "fault_cases", "system"], sort=False)[list(VALUES)].agg(
        ["mean", "min", "max"]
    )
    table.columns = [f"{value}_{stat}" for value, stat in table.columns]
    return table.reset_index()


def common_delays(cases: pd.DataFrame) -> pd.DataFrame:
    """지도 모델과 정상 전용 모델이 모두 탐지한 케이스의 지연을 시드 평균으로 구한다.

    i번째 지도 모델은 같은 시드의 Isolation Forest와, 모든 시드는 하나뿐인 z-score와 비교한다.
    """
    cases = with_all_systems(cases)
    rows = []
    supervised = cases[cases["model"].isin(SUPERVISED)]
    for (name, fault_cases, seed, system), first in supervised.groupby(
        [*KEY, "system"], sort=False
    ):
        for other in NORMAL_ONLY:
            other_seed = 0 if other == "zscore" else seed
            second = cases[
                (cases["model"] == other)
                & (cases["seed"] == other_seed)
                & (cases["system"] == system)
            ]
            key = {"model": name, "fault_cases": fault_cases, "system": system, "against": other}
            rows.append({**key, **common_delay(first, second)})
    groups = ["model", "fault_cases", "system", "against"]
    table = pd.DataFrame(rows).groupby(groups, sort=False).mean().reset_index()
    return table.rename(columns={"first_delay": "delay", "second_delay": "against_delay"})


def plot(summary: pd.DataFrame) -> None:
    """장애 사례 수를 가로축으로 전체 결과를 그린다. 세로 선은 10번 반복의 범위다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["AppleGothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    total = summary[summary["system"] == "all"]
    counts = sorted(total["fault_cases"].unique())
    figure, axes = plt.subplots(1, len(PANELS), figsize=(14, 4))
    for axis, (value, title) in zip(axes, PANELS.items(), strict=True):
        for i, (name, part) in enumerate(total.groupby("model", sort=False)):
            # 0건의 두 모델이 겹치지 않게 옆으로 조금씩 민다.
            x = [counts.index(c) + 0.06 * (i - 1.5) for c in part["fault_cases"]]
            mean = part[f"{value}_mean"]
            spread = [mean - part[f"{value}_min"], part[f"{value}_max"] - mean]
            axis.errorbar(x, mean, yerr=spread, marker="o", capsize=3, label=name)
        axis.set_title(title)
        axis.set_xticks(range(len(counts)), counts)
        axis.set_xlabel("학습 장애 사례 (건)")
        axis.set_ylim(bottom=0)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(RESULTS / "main.png", dpi=150)


def main() -> None:
    """모든 조합이 끝났는지 확인하고 표와 그래프를 저장한다."""
    cases = pd.read_csv(CASES)
    missing = set(conditions()) - set(cases[KEY].itertuples(index=False, name=None))
    if missing:
        raise SystemExit(f"{len(missing)}개 조합이 남았다. scripts.run_main을 먼저 끝낸다.")

    summary = summarize_seeds(cases)
    common = common_delays(cases)
    summary.to_csv(RESULTS / "main_summary.csv", index=False)
    common.to_csv(RESULTS / "main_common_delay.csv", index=False)
    plot(summary)
    print(summary[summary["system"] == "all"].to_string(index=False))
    print(common[common["system"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
