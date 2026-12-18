"""Load configs/archive.toml and resolve every raw-data path from the project root."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "archive.toml"


@dataclass(frozen=True)
class Dataset:
    name: str
    path: Path
    source: str = ""
    expected_files: int | None = None
    expected: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ArchiveConfig:
    file: Path
    registry: Path
    report_dir: Path
    archive_root: Path
    datasets: dict[str, Dataset]
    pipelines: dict[str, list[str]]
    batch: dict

    @property
    def workers(self) -> int:
        return int(self.batch["workers"]) or max(1, min(16, (os.cpu_count() or 4) - 2))

    def dataset(self, name: str) -> Dataset:
        if name not in self.datasets:
            raise KeyError(f"Unknown dataset {name!r}; configured: {', '.join(self.datasets)}")
        return self.datasets[name]

    def dataset_at(self, path) -> Dataset | None:
        """The configured dataset stored at this directory, if any."""
        target = Path(path).resolve()
        return next((d for d in self.datasets.values() if d.path.resolve() == target), None)

    def pipeline_input(self, pipeline: str, value=None) -> Path:
        """Turn a dataset name, a directory or None (= default) into an input directory.

        Configured datasets that the pipeline cannot interpret are refused. Other
        directories pass through, so ad-hoc inputs keep working.
        """
        accepted = self.pipelines[pipeline]
        value = accepted[0] if value in (None, "") else value
        if str(value) in self.datasets:
            path = self.datasets[str(value)].path
        else:
            path = Path(value)
        known = self.dataset_at(path)
        if known and known.name not in accepted:
            raise ValueError(f"Pipeline {pipeline!r} cannot interpret dataset {known.name!r}; "
                             f"it accepts: {', '.join(accepted)}")
        return path


def load_config(file=None) -> ArchiveConfig:
    return _load(Path(file or os.environ.get("APTAGEN_ARCHIVE_CONFIG") or DEFAULT_CONFIG).resolve())


@lru_cache(maxsize=None)
def _load(file: Path) -> ArchiveConfig:
    raw = tomllib.loads(file.read_text(encoding="utf-8"))
    archive_root = PROJECT_ROOT / raw["paths"]["archive_root"]  # an absolute path replaces the project root
    datasets = {name: Dataset(name, archive_root / d["folder"] if "folder" in d else PROJECT_ROOT / d["path"], d.get("source", ""),
                              d.get("expected_files"), d.get("expected", {}))
                for name, d in raw["datasets"].items()}
    for pipeline, names in raw["pipelines"].items():
        unknown = set(names) - set(datasets)
        if unknown or not names:
            raise ValueError(f"Pipeline {pipeline!r} has no or unknown datasets: {sorted(unknown)}")
    return ArchiveConfig(file, PROJECT_ROOT / raw["paths"]["registry"], PROJECT_ROOT / raw["paths"]["report_dir"],
                         archive_root, datasets, raw["pipelines"], raw["batch"])
