"""D 선택 규칙 테스트: 탈락 조건, 공통 탐지 케이스의 지연, 동률 처리를 확인한다."""

import numpy as np
import pandas as pd

from evaluation.selection import select_delay


def outcomes(results: dict) -> pd.DataFrame:
    """{D: [케이스별 지연 또는 "missed"/"pre_alarm"]}를 시드 1개의 판정 표로 만든다."""
    rows = []
    for delay, values in results.items():
        for i, value in enumerate(values):
            status = value if isinstance(value, str) else "detected"
            rows.append(
                {
                    "label_delay": delay,
                    "seed": 0,
                    "case_id": f"c{i}",
                    "status": status,
                    "delay": np.nan if isinstance(value, str) else value,
                }
            )
    return pd.DataFrame(rows)


def test_candidates_with_more_misses_or_pre_alarms_are_excluded():
    table, chosen = select_delay(
        outcomes(
            {
                0: [10, 10, "pre_alarm"],
                30: [10, 10, "missed"],
                60: [50, 50, 50],
                120: [60, 60, 60],
            }
        )
    )

    assert table.set_index("label_delay")["eligible"].tolist() == [False, False, True, True]
    assert chosen == 60


def test_delay_is_compared_on_cases_detected_by_every_candidate():
    # c2는 D=30에서 놓치므로 지연 비교에서 모두 뺀다.
    table, _ = select_delay(outcomes({0: [20, 20, 500], 30: [40, 40, "missed"], 120: [60, 60, 90]}))

    assert table["common_delay"].tolist() == [20, 40, 60]
    assert table["common_cases"].tolist() == [2, 2, 2]


def test_a_tie_goes_to_the_larger_delay():
    _, chosen = select_delay(outcomes({0: [30], 30: [30], 60: [40], 120: [40]}))
    assert chosen == 30


def test_seeds_are_averaged():
    first = outcomes({0: [10, "missed"], 120: [50, 50]})
    second = outcomes({0: [10, 10], 120: [50, "missed"]}).assign(seed=1)
    table, chosen = select_delay(pd.concat([first, second]))

    assert table["missed"].tolist() == [0.5, 0.5]
    assert chosen == 0
