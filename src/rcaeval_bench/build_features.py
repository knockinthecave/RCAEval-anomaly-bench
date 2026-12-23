"""Write one feature table per clip limit and window: python -m rcaeval_bench.build_features"""

from pathlib import Path

import pandas as pd

from rcaeval_bench.data import iter_case_dirs, load_case
from rcaeval_bench.features import WINDOWS, case_features, table_path
from rcaeval_bench.preprocess import CLIP, SENSITIVITY_CLIPS

DATA_ROOT = Path("data")
OUTPUT = DATA_ROOT / "features"


def main() -> None:
    cases = [load_case(directory, system) for system, directory in iter_case_dirs(DATA_ROOT)]
    if not cases:
        raise SystemExit(f"no cases under {DATA_ROOT.resolve()}; run from the repository root")

    for clip in (CLIP, *SENSITIVITY_CLIPS):
        for window in WINDOWS:
            table = pd.concat([case_features(c, window, clip) for c in cases], ignore_index=True)
            path = table_path(OUTPUT, window, clip)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
            print(clip, window, table.shape, table["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
