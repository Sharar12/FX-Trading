"""YAML configuration with attribute access and dotted CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .env import ROOT


class Config(dict):
    """Nested dict with attribute access: cfg.train.epochs."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        def unwrap(v: Any) -> Any:
            if isinstance(v, dict):
                return {k: unwrap(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [unwrap(x) for x in v]
            return v

        return {k: unwrap(v) for k, v in self.items()}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None,
                base_path: str | Path | None = None) -> Config:
    """Load a YAML config, merged over a base config (default: configs/default.yaml)."""
    path = Path(path)
    if not path.is_absolute():
        candidate = ROOT / path
        path = candidate if candidate.exists() else path
    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    base_file = Path(base_path) if base_path is not None else ROOT / "configs" / "default.yaml"
    if not base_file.is_absolute():
        base_file = ROOT / base_file
    base: dict = {}
    if base_file.exists() and base_file.resolve() != path.resolve():
        with open(base_file, "r", encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}

    cfg = _deep_merge(base, user_cfg)
    cfg.setdefault("_config_path", str(path))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return Config(cfg)
