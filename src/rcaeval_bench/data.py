"""Load RCAEval RE1 metric cases into one common shape."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# OB has only data.csv; SS and TT data.csv hold raw metrics that we do not use.
METRIC_FILES = {"ob": "data.csv", "ss": "simple_data.csv", "tt": "simple_data.csv"}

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

# This OB case also carries columns of services that are not part of Online Boutique.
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
    system: str
    service: str
    fault_type: str
    repetition: int
    inject_time: int
    data: pd.DataFrame  # indexed by time (seconds), one "<service>_<metric>" column each

    @property
    def case_id(self) -> str:
        return f"{self.system}/{self.service}_{self.fault_type}/{self.repetition}"


def metric_kind(column: str) -> str:
    """Map a "<service>_<metric>" column to one of the five metric kinds."""
    suffix = column.rsplit("_", 1)[-1]
    if suffix not in KINDS:
        raise ValueError(f"unknown metric column: {column}")
    return KINDS[suffix]


def iter_case_dirs(data_root: Path) -> Iterator[tuple[str, Path]]:
    """Yield (system, case directory) for every downloaded case, in a stable order."""
    for system in METRIC_FILES:
        for path in sorted(
            data_root.glob(f"re1-{system}/RE1-{system.upper()}/*/*/inject_time.txt")
        ):
            yield system, path.parent


def load_case(directory: Path, system: str) -> Case:
    service, fault_type = directory.parent.name.rsplit("_", 1)
    repetition = int(directory.name)

    raw = pd.read_csv(directory / METRIC_FILES[system])
    # pandas renames a repeated "time" header to "time.1"; the first one is kept.
    raw = raw.drop(columns="time.1", errors="ignore")
    raw = raw.dropna(subset=["time"])
    data = raw.set_index(raw["time"].astype("int64")).drop(columns="time")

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
