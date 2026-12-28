"""데이터 읽기: 세 시스템의 metric 케이스를 같은 모양으로 불러온다.

- OB는 data.csv, SS와 TT는 simple_data.csv를 쓴다.
- 빈 time 행, 중복 time 열, 다른 시스템 서비스가 섞인 열을 정리한다.
- 빈 값은 직전 값으로 채운다(미래 값은 쓰지 않는다).
- 열 이름을 5가지 지표 종류(cpu, mem, latency, error, workload)로 분류한다.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# OB는 data.csv뿐이다. SS와 TT의 data.csv는 원시 지표라서 쓰지 않는다.
METRIC_FILES = {"ob": "data.csv", "ss": "simple_data.csv", "tt": "simple_data.csv"}

RE2_METRIC_FILE = "simple_metrics.csv"
# RE2에만 있는 지표. 피처의 5종에 없어 버린다.
UNUSED_METRICS = {"diskio", "socket"}

KINDS = {
    "cpu": "cpu",
    "mem": "mem",
    "load": "workload",
    "workload": "workload",
    "latency": "latency",
    "latency-50": "latency",
    "latency-90": "latency",
    "error": "error",
}

# 이 OB 케이스에는 Online Boutique에 없는 서비스의 열이 섞여 있다.
FOREIGN_SERVICES = {
    "ob/productcatalogservice_cpu/3": {
        "carts",
        "catalogue",
        "front-end",
        "orders",
        "InboundPassthroughClusterIpv4",
    }
}


@dataclass(frozen=True)
class Case:
    """장애 케이스 하나: 식별 정보, 주입 시각, metric 표."""

    system: str
    service: str
    fault_type: str
    repetition: int
    inject_time: int
    data: pd.DataFrame  # 시각(초) 인덱스, "<서비스>_<지표>" 열

    @property
    def case_id(self) -> str:
        return f"{self.system}/{self.service}_{self.fault_type}/{self.repetition}"


def metric_kind(column: str) -> str:
    """ "<서비스>_<지표>" 열 이름을 5가지 지표 종류 중 하나로 바꾼다."""
    suffix = column.rsplit("_", 1)[-1]
    if suffix not in KINDS:
        raise ValueError(f"알 수 없는 지표 열: {column}")
    return KINDS[suffix]


def iter_case_dirs(data_root: Path) -> Iterator[tuple[str, Path]]:
    """내려받은 모든 케이스를 (시스템, 폴더) 쌍으로 항상 같은 순서로 돌려준다."""
    for system in METRIC_FILES:
        for path in sorted(
            data_root.glob(f"re1-{system}/RE1-{system.upper()}/*/*/inject_time.txt")
        ):
            yield system, path.parent


def iter_re2_case_dirs(data_root: Path) -> Iterator[tuple[str, Path]]:
    """RE2 케이스를 (시스템, 폴더) 쌍으로 항상 같은 순서로 돌려준다."""
    for system in METRIC_FILES:
        for path in sorted(
            data_root.glob(f"re2-{system}/RE2-{system.upper()}/*/*/{RE2_METRIC_FILE}")
        ):
            yield system, path.parent


def load_case(directory: Path, system: str, metric_file: str | None = None) -> Case:
    """케이스 폴더 하나를 읽어 정리된 Case로 만든다. metric_file이 없으면 RE1 파일을 쓴다."""
    service, fault_type = directory.parent.name.rsplit("_", 1)
    repetition = int(directory.name)

    raw = pd.read_csv(directory / (metric_file or METRIC_FILES[system]))
    # pandas는 중복된 "time" 열을 "time.1"로 바꾼다. 첫 번째 열을 쓴다.
    raw = raw.drop(columns="time.1", errors="ignore")
    raw = raw.dropna(subset=["time"])
    data = raw.set_index(raw["time"].astype("int64")).drop(columns="time")

    data = data.drop(columns=[c for c in data.columns if c.rsplit("_", 1)[-1] in UNUSED_METRICS])

    foreign = FOREIGN_SERVICES.get(f"{system}/{service}_{fault_type}/{repetition}", set())
    data = data.drop(columns=[c for c in data.columns if c.rsplit("_", 1)[0] in foreign])

    return Case(
        system=system,
        service=service,
        fault_type=fault_type,
        repetition=repetition,
        inject_time=int((directory / "inject_time.txt").read_text().strip()),
        data=data.ffill().astype("float64"),
    )
