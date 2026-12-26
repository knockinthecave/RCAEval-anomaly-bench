"""D 선택: 검증 구간의 케이스 판정으로 학습에서 빼는 장애 초반 길이를 고른다."""

import pandas as pd

REFERENCE_DELAY = 120
TIE_DECIMALS = 6  # 평균의 부동소수점 오차를 같은 값으로 본다


def select_delay(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """모델 하나의 판정 결과로 후보별 요약과 고른 D를 돌려준다.

    outcomes의 열: label_delay(D), seed, case_id, status, delay(탐지 지연).
    사전 경보와 놓침이 D=120초보다 많지 않은 후보 중 지연이 가장 짧은 것을 고른다.
    지연은 시드마다 모든 후보가 탐지한 케이스의 중앙값을 구해 평균한다.
    """
    flags = outcomes.assign(
        pre_alarm=outcomes["status"] == "pre_alarm", missed=outcomes["status"] == "missed"
    )
    counts = flags.groupby(["label_delay", "seed"])[["pre_alarm", "missed"]].sum()
    table = counts.groupby("label_delay").mean()

    detected = outcomes[outcomes["status"] == "detected"]
    candidates = outcomes["label_delay"].nunique()
    found = detected.groupby(["seed", "case_id"])["label_delay"].transform("nunique")
    common = detected[found == candidates]
    medians = common.groupby(["label_delay", "seed"])["delay"].median()
    table["common_delay"] = medians.groupby("label_delay").mean()
    table["common_cases"] = common.groupby("label_delay").size() / outcomes["seed"].nunique()

    reference = table.loc[REFERENCE_DELAY]
    table["eligible"] = (table["pre_alarm"] <= reference["pre_alarm"]) & (
        table["missed"] <= reference["missed"]
    )
    eligible = table[table["eligible"]]
    delays = eligible["common_delay"].round(TIE_DECIMALS)
    # 공통으로 탐지한 케이스가 없으면 비교할 수 없으므로 기준값을 쓴다.
    if delays.isna().all():
        return table.reset_index(), REFERENCE_DELAY
    chosen = int(delays[delays == delays.min()].index.max())
    return table.reset_index(), chosen
