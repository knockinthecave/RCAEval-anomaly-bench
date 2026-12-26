"""분할: (시스템, 장애 유형)마다 주입 시각 순으로 자른다.

- 케이스 단위로 나눠 한 케이스가 양쪽에 함께 들어가지 않는다.
- 그룹의 25케이스 중 오래된 20은 학습, 최신 5는 테스트다.
- D를 고를 때는 학습 20을 다시 오래된 15(학습)와 최신 5(검증)로 나눈다.
- 임계값을 정할 때는 학습 데이터 안에서 4개로 나눈다.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TRAIN_SHARE = 0.8  # 25케이스 중 20
VALIDATION_TRAIN_SHARE = 0.75  # 학습 20케이스 중 15
INNER_FOLDS = 4


def cases_of(table: pd.DataFrame) -> pd.DataFrame:
    """케이스 목록을 주입 시각 순으로 돌려준다."""
    columns = ["case_id", "system", "fault_type", "inject_time"]
    return table[columns].drop_duplicates("case_id").sort_values(["inject_time", "case_id"])


def oldest_within_fault(table: pd.DataFrame, share: float = TRAIN_SHARE) -> np.ndarray:
    """(시스템, 장애 유형)마다 오래된 share 비율 케이스의 행."""
    cases = cases_of(table)
    groups = cases.groupby(["system", "fault_type"])
    old = groups.cumcount() < (groups["case_id"].transform("size") * share).astype(int)
    return table["case_id"].isin(cases.loc[old, "case_id"]).to_numpy()


def case_folds(table: pd.DataFrame, folds: int, seed: int) -> list[np.ndarray]:
    """학습 데이터 안의 검증용 행 묶음. 임계값을 정할 때만 쓴다."""
    cases = cases_of(table).reset_index(drop=True)
    strata = cases["system"] + "/" + cases["fault_type"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [
        table["case_id"].isin(cases.loc[held, "case_id"]).to_numpy()
        for _, held in splitter.split(cases, strata)
    ]
