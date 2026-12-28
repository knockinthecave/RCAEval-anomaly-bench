"""학습과 임계값 결정: 학습에 쓰지 않은 점수로 모델마다 임계값 하나를 정한다."""

import numpy as np
import pandas as pd

from evaluation.metrics import case_peaks, fit_threshold
from evaluation.splits import INNER_FOLDS, case_folds
from models.detectors import MODELS, Scorer


def train_and_threshold(train: pd.DataFrame, name: str, seed: int) -> tuple[Scorer, float]:
    """전체로 학습한 모델과, 4-fold의 검증용 점수로 정한 임계값을 돌려준다.

    train에는 add_labels로 붙인 label 열이 있어야 한다.
    """
    score, peaks = train_and_peaks(train, name, seed)
    return score, fit_threshold(peaks)


def train_and_peaks(train: pd.DataFrame, name: str, seed: int) -> tuple[Scorer, pd.Series]:
    """전체로 학습한 모델과, 임계값을 정할 케이스별 최고 점수를 돌려준다.

    train에는 add_labels로 붙인 label 열이 있어야 한다.
    """
    fit = MODELS[name]
    score = fit(train, seed)
    if name == "zscore":  # 학습이 없으므로 그대로 검증 점수가 된다
        oof = score(train)
    else:
        oof = np.full(len(train), np.nan)
        for held in case_folds(train, INNER_FOLDS, seed):
            oof[held] = fit(train[~held], seed)(train[held])
    return score, case_peaks(train, oof)
