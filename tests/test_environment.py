import importlib

import pytest


@pytest.mark.parametrize(
    "name", ["numpy", "pandas", "pyarrow", "sklearn", "xgboost", "rcaeval_bench"]
)
def test_import(name):
    importlib.import_module(name)
