"""Write one feature table per window length: python -m rcaeval_bench.build_features"""

from pathlib import Path

import pandas as pd

from rcaeval_bench.data import iter_case_dirs, load_case
from rcaeval_bench.features import WINDOWS, case_features

DATA_ROOT = Path("data")
OUTPUT = DATA_ROOT / "features"


def main() -> None:
    cases = [load_case(directory, system) for system, directory in iter_case_dirs(DATA_ROOT)]
    if not cases:
        raise SystemExit(f"no cases under {DATA_ROOT.resolve()}; run from the repository root")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        table = pd.concat([case_features(case, window) for case in cases], ignore_index=True)
        table.to_parquet(OUTPUT / f"window_{window:03d}.parquet", index=False)
        print(window, table.shape, table["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
