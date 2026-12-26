"""피처 테이블 생성: 모든 케이스의 (서비스, 60초 윈도우)를 parquet 파일 하나로 만든다.

실행(저장소 루트에서): python -m scripts.build_features
결과: data/features/service_window_060.parquet
"""

from pathlib import Path

import pandas as pd

from dataset.features import case_features, table_path
from dataset.loader import iter_case_dirs, load_case

DATA_ROOT = Path("data")
OUTPUT = DATA_ROOT / "features"


def main() -> None:
    """모든 케이스를 읽어 피처 테이블을 저장한다."""
    cases = [load_case(directory, system) for system, directory in iter_case_dirs(DATA_ROOT)]
    if not cases:
        raise SystemExit(f"{DATA_ROOT.resolve()}에 케이스가 없다. 저장소 루트에서 실행한다.")

    table = pd.concat([case_features(c) for c in cases], ignore_index=True)
    path = table_path(OUTPUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    print(table.shape, table.groupby("system").size().to_dict())


if __name__ == "__main__":
    main()
