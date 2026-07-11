"""
Session-aware data loading utilities for the Streamlit dashboard.

Loads artifacts from a session directory (data/sessions/{timestamp}/)
or the demo directory (data/demo/).

Call load_session(session_dir) to get all artifacts at once.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

_ROOT = Path(__file__).parent.parent


def get_demo_dir() -> Path:
    """Return the path to the pre-computed demo results."""
    import sys
    sys.path.insert(0, str(_ROOT))
    from src.utils.config import load_config
    cfg = load_config()
    return _ROOT / cfg.paths.demo


def get_latest_session_dir() -> Path | None:
    """Return the path to the most recently created session directory, or None."""
    import sys
    sys.path.insert(0, str(_ROOT))
    from src.utils.config import load_config
    cfg = load_config()
    sessions_root = _ROOT / cfg.paths.sessions
    if not sessions_root.exists():
        return None
    subdirs = sorted(
        [d for d in sessions_root.iterdir() if d.is_dir()],
        key=lambda d: d.name,
        reverse=True,
    )
    return subdirs[0] if subdirs else None


def session_ready(session_dir: Path) -> bool:
    """Check that a session directory has all required output files."""
    required = [
        "pipeline_meta.json",
        "evaluation_report.json",
        "model_comparison.csv",
        "test_predictions.csv",
        "shap_summary.json",
        "shap_values.npy",
        "shap_feature_names.json",
        "roc_curves.json",
    ]
    return all((session_dir / f).exists() for f in required)


def load_session(session_dir: Path) -> dict:
    """
    Load all dashboard artifacts from a session directory.

    Returns a dict with keys:
        meta, report, comparison, predictions, shap_summary,
        shap_values, feat_names, roc_curves, profile (optional)
    """
    d = session_dir

    with open(d / "pipeline_meta.json") as f:
        meta = json.load(f)

    with open(d / "evaluation_report.json") as f:
        report = json.load(f)

    comparison = pd.read_csv(d / "model_comparison.csv")

    predictions = pd.read_csv(d / "test_predictions.csv")

    with open(d / "shap_summary.json") as f:
        shap_summary = json.load(f)

    shap_values = np.load(d / "shap_values.npy")

    with open(d / "shap_feature_names.json") as f:
        feat_names = json.load(f)

    with open(d / "roc_curves.json") as f:
        roc_curves = json.load(f)

    profile = {}
    if (d / "profile.json").exists():
        with open(d / "profile.json") as f:
            profile = json.load(f)

    stability = None
    if (d / "stability_results.json").exists():
        with open(d / "stability_results.json") as f:
            stability = json.load(f)

    return {
        "meta": meta,
        "report": report,
        "comparison": comparison,
        "predictions": predictions,
        "shap_summary": shap_summary,
        "shap_values": shap_values,
        "feat_names": feat_names,
        "roc_curves": roc_curves,
        "profile": profile,
        "stability": stability,
        "session_dir": session_dir,
    }


def load_preprocessors(session_dir: Path) -> dict:
    """Load the fitted preprocessors bundle from a session directory."""
    return joblib.load(session_dir / "preprocessors.joblib")


def load_best_model(session_dir: Path):
    """Load the best trained model from a session directory."""
    with open(session_dir / "pipeline_meta.json") as f:
        meta = json.load(f)
    best = meta["best_model"]
    return joblib.load(session_dir / "models" / f"{best}_best.joblib")


def load_config_obj():
    """Load project config."""
    import sys
    sys.path.insert(0, str(_ROOT))
    from src.utils.config import load_config
    return load_config()


def tier_color_map() -> dict[str, str]:
    from dashboard.styles import TIER_COLORS
    return TIER_COLORS


def format_currency(value: float, currency: str = "USD") -> str:
    symbol = "$" if currency == "USD" else currency
    return f"{symbol}{value:,.0f}"


def get_active_session_dir() -> tuple[Path | None, bool]:
    """
    Return (session_dir, is_demo) for the currently active session.
    Checks Streamlit session_state first, then falls back to demo dir.
    Returns (None, False) if nothing is available.
    """
    import streamlit as _st
    _s = _st.session_state.get("session_dir")
    if _s and session_ready(Path(_s)):
        _is_demo = _st.session_state.get("demo_mode", False)
        return Path(_s), _is_demo
    dd = get_demo_dir()
    if session_ready(dd):
        return dd, True
    return None, False


def load_registry_for_active_session() -> tuple[list[dict], str]:
    """
    Load the model version history for whatever dataset the currently
    active dashboard session belongs to.

    Returns:
        (versions, dataset_key) — versions is a list of registry entries
        (newest first), dataset_key is the resolved key ("demo" or a
        dataset hash). Returns ([], "") if no active session or registry
        is empty/disabled.
    """
    import sys
    sys.path.insert(0, str(_ROOT))
    from src.utils.config import load_config
    from src.models.registry import get_version_history, get_dataset_key_for_path

    cfg = load_config()
    if not cfg.registry.enabled:
        return [], ""

    session_dir, _is_demo = get_active_session_dir()
    if session_dir is None:
        return [], ""

    dataset_key = get_dataset_key_for_path(None, session_dir)
    versions = get_version_history(dataset_key, cfg, root=_ROOT)
    return versions, dataset_key
