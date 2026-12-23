"""피처 테이블 생성: 점수 상한과 윈도우 길이마다 parquet 파일 하나를 만든다.

실행(저장소 루트에서): python -m scripts.build_features
결과: data/features/clip_XXX/window_XXX.parquet
"""

from pathlib import Path

import pandas as pd

from dataset.features import WINDOWS, case_features, table_path
from dataset.loader import iter_case_dirs, load_case
from dataset.preprocess import CLIP, SENSITIVITY_CLIPS

DATA_ROOT = Path("data")
OUTPUT = DATA_ROOT / "features"


def main() -> None:
    """모든 케이스를 읽어 피처 테이블을 저장한다."""
    cases = [load_case(directory, system) for system, directory in iter_case_dirs(DATA_ROOT)]
    if not cases:
        raise SystemExit(f"{DATA_ROOT.resolve()}에 케이스가 없다. 저장소 루트에서 실행한다.")

    for clip in (CLIP, *SENSITIVITY_CLIPS):
        for window in WINDOWS:
            table = pd.concat([case_features(c, window, clip) for c in cases], ignore_index=True)
            path = table_path(OUTPUT, window, clip)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
            print(clip, window, table.shape, table["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
