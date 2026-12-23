"""탐지 모델 4종: z-score, Isolation Forest, Random Forest, XGBoost.

모든 모델은 윈도우마다 점수 하나를 내며, 점수가 높을수록 이상에 가깝다.
경보를 낼지는 여기서 정하지 않고 evaluation/metrics.py의 임계값 규칙이 정한다.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier

from dataset.features import FEATURE_COLUMNS
from evaluation.metrics import zscore_scores

Scorer = Callable[[pd.DataFrame], np.ndarray]
THREADS = 8


def fit_zscore(train: pd.DataFrame, seed: int) -> Scorer:
    """학습 없이 평소에서 벗어난 정도를 점수로 쓴다."""
    return zscore_scores


def fit_isolation_forest(train: pd.DataFrame, seed: int) -> Scorer:
    """정상 윈도우만으로 학습한다."""
    normal = train.loc[train["label"] == 0, FEATURE_COLUMNS].to_numpy()
    model = IsolationForest(n_estimators=100, random_state=seed, n_jobs=THREADS).fit(normal)
    return lambda table: -model.score_samples(table[FEATURE_COLUMNS].to_numpy())


def fit_random_forest(train: pd.DataFrame, seed: int) -> Scorer:
    """정상과 장애 윈도우로 학습한다. 점수는 장애일 확률."""
    labelled = train[train["label"] >= 0]
    model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=THREADS)
    model.fit(labelled[FEATURE_COLUMNS].to_numpy(), labelled["label"].to_numpy())
    return lambda table: model.predict_proba(table[FEATURE_COLUMNS].to_numpy())[:, 1]


def fit_xgboost(train: pd.DataFrame, seed: int) -> Scorer:
    """정상과 장애 윈도우로 학습한다."""
    labelled = train[train["label"] >= 0]
    model = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=THREADS
    )
    model.fit(labelled[FEATURE_COLUMNS].to_numpy(), labelled["label"].to_numpy())
    # 확률은 1에서 뭉쳐 순서가 사라지므로 원시 점수(margin)를 쓴다.
    return lambda table: model.predict(table[FEATURE_COLUMNS].to_numpy(), output_margin=True)


MODELS = {
    "zscore": fit_zscore,
    "isolation_forest": fit_isolation_forest,
    "random_forest": fit_random_forest,
    "xgboost": fit_xgboost,
}
