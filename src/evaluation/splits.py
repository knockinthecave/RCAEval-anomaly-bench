"""분할: 오래된 케이스로 학습하고 최신 케이스로 테스트한다.

- 케이스 단위로 나눠 한 케이스가 학습과 테스트에 함께 들어가지 않는다.
- 기본은 (시스템, 장애 유형)마다 오래된 80%를 학습에 쓴다.
- 임계값을 정할 때는 학습 데이터 안에서 다시 4개로 나눈다.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TRAIN_SHARE = 0.8
INNER_FOLDS = 4


def cases_of(table: pd.DataFrame) -> pd.DataFrame:
    """케이스 목록을 주입 시각 순으로 돌려준다."""
    columns = ["case_id", "system", "fault_type", "inject_time"]
    return table[columns].drop_duplicates("case_id").sort_values(["inject_time", "case_id"])


def oldest_within_fault(table: pd.DataFrame) -> np.ndarray:
    """(시스템, 장애 유형)마다 오래된 80% 케이스의 행."""
    groups = cases_of(table).groupby(["system", "fault_type"])
    old = groups.cumcount() < (groups["case_id"].transform("size") * TRAIN_SHARE).astype(int)
    return table["case_id"].isin(cases_of(table).loc[old, "case_id"]).to_numpy()


def oldest_overall(table: pd.DataFrame) -> np.ndarray:
    """시스템과 장애 유형을 무시하고 전체에서 오래된 80% 케이스의 행."""
    cases = cases_of(table)
    old = cases["case_id"].iloc[: int(len(cases) * TRAIN_SHARE)]
    return table["case_id"].isin(old).to_numpy()


def case_folds(table: pd.DataFrame, folds: int, seed: int) -> list[np.ndarray]:
    """학습 데이터 안의 검증용 행 묶음. 임계값을 정할 때만 쓴다."""
    cases = cases_of(table).reset_index(drop=True)
    strata = cases["system"] + "/" + cases["fault_type"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [
        table["case_id"].isin(cases.loc[held, "case_id"]).to_numpy()
        for _, held in splitter.split(cases, strata)
    ]
