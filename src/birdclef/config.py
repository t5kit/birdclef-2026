"""Configuration loading.

Layers are merged in this order: base.yaml (competition-wide) -> paths/*.yaml (where it runs)
-> exp/*.yaml (the experiment), then environment variables override the paths.

Config files are looked up in: the given path -> configs bundled in the wheel -> the repo's configs/.
--exp and --paths accept short names (e.g. exp000 -> configs/exp/exp000_melstats_logreg.yaml).

  BIRDCLEF_DATA_ROOT       overrides paths.data_root
  BIRDCLEF_PROCESSED_ROOT  overrides paths.processed_root
  BIRDCLEF_OUTPUT_ROOT     overrides paths.output_root
  BIRDCLEF_PERCH_MODEL_DIR overrides paths.perch_model_dir
  BIRDCLEF_CNN_MODEL_DIR   overrides paths.cnn_model_dir
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_BASE = Path("configs/base.yaml")
DEFAULT_PATHS = Path("configs/paths/local.yaml")

PACKAGE_CONFIGS = Path(__file__).resolve().parent / "configs"
REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"

ENV_OVERRIDES = {
    "BIRDCLEF_DATA_ROOT": "data_root",
    "BIRDCLEF_PROCESSED_ROOT": "processed_root",
    "BIRDCLEF_OUTPUT_ROOT": "output_root",
    "BIRDCLEF_PERCH_MODEL_DIR": "perch_model_dir",
    "BIRDCLEF_CNN_MODEL_DIR": "cnn_model_dir",
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge dicts (override wins; lists are replaced)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def config_roots() -> list[Path]:
    return [r for r in (PACKAGE_CONFIGS, REPO_CONFIGS) if r.is_dir()]


def resolve_config(path: str | Path, kind: str | None = None) -> Path:
    """Find a config file: the path as given -> under configs/ -> a short name for `kind`."""
    p = Path(path)
    if p.exists():
        return p
    rel = Path(*p.parts[1:]) if p.parts and p.parts[0] == "configs" else p
    for root in config_roots():
        if (root / rel).is_file():
            return root / rel
    if kind and len(p.parts) == 1:
        stem = p.name.removesuffix(".yaml")
        for root in config_roots():
            hits = sorted((root / kind).glob(f"{stem}*.yaml"))
            exact = [h for h in hits if h.stem == stem]
            if exact or len(hits) == 1:
                return (exact or hits)[0]
            if len(hits) > 1:
                raise FileNotFoundError(
                    f"config {path!r} is ambiguous (candidates: {[h.stem for h in hits]})"
                )
    known = sorted(h.stem for r in config_roots() for h in (r / (kind or "exp")).glob("*.yaml"))
    raise FileNotFoundError(f"config not found: {path} (bundled: {known})")


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _find_kaggle_data_root(configured: Path, slug: str) -> Path:
    """On Kaggle the data is mounted in one of two places; try the other if needed."""
    if configured.exists() or not str(configured).startswith("/kaggle/input"):
        return configured
    for cand in (Path("/kaggle/input") / slug, Path("/kaggle/input/competitions") / slug):
        if cand.exists():
            return cand
    return configured


# Big competition folders: skipped when searching /kaggle/input (walking them takes minutes).
_SKIP_DIRS = {"train_audio", "train_soundscapes", "test_soundscapes"}


def find_files(root: Path, name: str) -> list[Path]:
    """All files called `name` under `root`, without walking the audio folders."""
    hits = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        if name in filenames:
            hits.append(Path(dirpath) / name)
    return hits


@dataclass
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def data_root(self) -> Path:
        slug = self.raw["competition"]["kaggle_slug"]
        return _find_kaggle_data_root(Path(self.raw["paths"]["data_root"]), slug)

    @property
    def processed_root(self) -> Path:
        return Path(self.raw["paths"]["processed_root"])

    @property
    def output_root(self) -> Path:
        return Path(self.raw["paths"]["output_root"])

    @property
    def experiment_name(self) -> str:
        return self.raw.get("experiment", {}).get("name", "unnamed")

    @property
    def experiment_dir(self) -> Path:
        return self.output_root / self.experiment_name

    @property
    def sample_rate(self) -> int:
        return int(self.raw["audio"]["sample_rate"])

    @property
    def segment_sec(self) -> int:
        return int(self.raw["audio"]["segment_sec"])

    @property
    def folds_csv(self) -> Path:
        return self.processed_root / self.raw["cv"]["folds_file"]

    @property
    def species_folds_csv(self) -> Path:
        return self.processed_root / self.raw["cv"]["species_folds_file"]

    @property
    def perch_model_dir(self) -> Path:
        """Folder with perch_v2.onnx and labels.csv: the configured one, or one found under it."""
        root = Path(self.raw["paths"].get("perch_model_dir", "data/models/perch_v2_onnx"))
        if (root / "perch_v2.onnx").exists():
            return root
        hits = sorted(p.parent for p in find_files(root, "perch_v2.onnx"))
        hits = [h for h in hits if (h / "labels.csv").exists()]
        if not hits:
            raise FileNotFoundError(f"no perch_v2.onnx under {root}; see configs/paths/local.yaml")
        return hits[0]

    @property
    def cnn_model_dir(self) -> Path:
        """Folder with cnn.onnx (the Perch-distilled CNN): the configured one, or one under it."""
        root = Path(self.raw["paths"].get("cnn_model_dir", "data/models/cnn"))
        if (root / "cnn.onnx").exists():
            return root
        hits = sorted(p.parent for p in find_files(root, "cnn.onnx"))
        if not hits:
            raise FileNotFoundError(f"no cnn.onnx under {root}; see configs/paths/local.yaml")
        return hits[0]

    def data_path(self, key: str) -> Path:
        """Path under data_root for a file/folder name from the `competition` section."""
        return self.data_root / self.raw["competition"][key]


def load_config(
    exp: str | Path | None = None,
    *,
    paths: str | Path | None = None,
    base: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Config:
    env = os.environ if env is None else env
    raw = _read_yaml(resolve_config(base or DEFAULT_BASE))
    raw = deep_merge(raw, _read_yaml(resolve_config(paths or DEFAULT_PATHS, "paths")))
    if exp:
        raw = deep_merge(raw, _read_yaml(resolve_config(exp, "exp")))
    raw.setdefault("paths", {})
    for env_key, path_key in ENV_OVERRIDES.items():
        if env.get(env_key):
            raw["paths"][path_key] = env[env_key]
    return Config(raw)
