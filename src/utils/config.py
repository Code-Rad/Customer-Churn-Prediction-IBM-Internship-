"""
Configuration loader for the Customer Churn Prediction System.

Loads config/config.yaml and exposes all settings via dot-notation access.
This is the single source of truth for all project parameters — nothing
is hardcoded in source files.
"""

import yaml
from pathlib import Path


class _DotDict:
    """Wraps a nested dict to allow dot-notation attribute access."""

    def __init__(self, d: dict) -> None:
        for k, v in d.items():
            setattr(self, k, _DotDict(v) if isinstance(v, dict) else v)

    def __repr__(self) -> str:
        return str(self.__dict__)


def load_config(path: str | None = None) -> _DotDict:
    """
    Load and return the project configuration.

    Args:
        path: Optional path to a config YAML file. Defaults to config/config.yaml
              relative to the project root.

    Returns:
        _DotDict: Nested config object with dot-notation access.
                  e.g. cfg.dataset.path, cfg.models.cv_folds
    """
    if path is None:
        root = Path(__file__).parent.parent.parent
        path = root / "config" / "config.yaml"
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _DotDict(raw)
