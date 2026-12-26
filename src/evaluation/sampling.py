"""장애 사례 뽑기: (시스템, 장애 유형) 그룹마다 학습에 쓸 장애 케이스를 고른다.

정상 윈도우는 모든 학습 케이스의 것을 그대로 두고, 장애 윈도우만 뽑은 케이스의 것을 남긴다.
"""

import numpy as np
import pandas as pd

from evaluation.splits import cases_of


def sample_fault_cases(train: pd.DataFrame, per_group: int, seed: int) -> set[str]:
    """그룹마다 per_group개 케이스를 무작위로 뽑는다.

    seed가 같으면 그룹 안의 순서가 같아, 적게 뽑은 사례는 많이 뽑은 사례에 포함된다.
    """
    cases = cases_of(train)
    shuffled = cases.iloc[np.random.default_rng(seed).permutation(len(cases))]
    groups = shuffled.groupby(["system", "fault_type"])
    if groups.size().min() < per_group:
        raise ValueError(f"그룹의 케이스가 {per_group}개보다 적다")
    return set(groups.head(per_group)["case_id"])


def keep_fault_windows(labelled: pd.DataFrame, case_ids: set[str]) -> pd.DataFrame:
    """뽑지 않은 케이스의 장애 윈도우를 학습에서 뺀다(label -1). 정상 윈도우는 그대로다."""
    drop = (labelled["label"] == 1) & ~labelled["case_id"].isin(case_ids)
    return labelled.assign(label=labelled["label"].mask(drop, -1))
