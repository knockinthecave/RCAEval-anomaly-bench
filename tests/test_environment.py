"""실행 환경 테스트: 필요한 라이브러리와 패키지가 불러와지는지 확인한다."""

import importlib

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "numpy",
        "pandas",
        "pyarrow",
        "sklearn",
        "xgboost",
        "dataset",
        "models",
        "evaluation",
        "scripts",
    ],
)
def test_import(name):
    importlib.import_module(name)
