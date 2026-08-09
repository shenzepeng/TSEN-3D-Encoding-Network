"""YAML configuration loading."""

from __future__ import annotations

import yaml


class Config(dict):
    """A dict with attribute-style access, built recursively from YAML."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


def _to_config(obj):
    if isinstance(obj, dict):
        return Config({k: _to_config(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_config(v) for v in obj]
    return obj


def load_config(path: str) -> Config:
    """Load a YAML config file into a :class:`Config` tree."""
    with open(path, "r", encoding="utf-8") as f:
        return _to_config(yaml.safe_load(f))
