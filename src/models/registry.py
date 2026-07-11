"""
Model versioning registry for the Customer Churn Prediction System.

Tracks every completed training run in a lightweight JSON file
(data/registry/model_registry.json) without duplicating model artifacts —
each entry references an existing session directory.

Concepts:
    Entry      — one completed training run (one registry record).
    Dataset key — identifies "the same dataset" across multiple training
                  runs over time, so versions can be compared against
                  each other. Uses the dataset hash when available
                  (real user uploads), or the string "demo" for IBM
                  Telco demo runs (which have no dataset_hash.txt by
                  design — see pipeline.py Phase 2 caching).
    Active version — the session marked as "in use" for a given dataset
                  key. Exactly one active version per dataset key at a
                  time. Promotion is always explicit — register_model()
                  NEVER auto-promotes; the first registered version for
                  a new dataset key is auto-activated (nothing to compare
                  against yet), but every subsequent version requires an
                  explicit promote_version() call.

This module performs simple file-based JSON read-modify-write. It is
not designed for concurrent multi-process writes (consistent with this
being a single-tenant system per CLAUDE.md's documented architecture).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _registry_path(cfg: _DotDict, root: Path) -> Path:
    """Return the full path to model_registry.json, creating its directory if needed."""
    reg_dir = root / cfg.registry.path
    reg_dir.mkdir(parents=True, exist_ok=True)
    return reg_dir / cfg.registry.filename


def _load_registry(cfg: _DotDict, root: Path) -> dict:
    """
    Load the registry file, or return an empty structure if it doesn't exist yet.

    Structure:
        {
            "datasets": {
                "<dataset_key>": {
                    "active_session": "<session_dir_name>" | null,
                    "versions": [
                        {
                            "session_dir": str,
                            "model_name": str,
                            "auc": float,
                            "registered_at": str (ISO timestamp),
                            "quick_mode": bool,
                            "n_train": int,
                            "n_test": int,
                            "promoted": bool
                        },
                        ...
                    ]
                }
            }
        }
    """
    path = _registry_path(cfg, root)
    if not path.exists():
        return {"datasets": {}}
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(f"Registry file unreadable ({exc}), starting fresh")
        return {"datasets": {}}


def _save_registry(registry: dict, cfg: _DotDict, root: Path) -> None:
    path = _registry_path(cfg, root)
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)


def _dataset_key_for_session(session_dir: Path) -> str:
    """
    Derive the dataset key for a session: the dataset_hash.txt contents
    if present (real user upload), else "demo" (IBM Telco demo runs,
    which intentionally have no dataset_hash.txt per Phase 2 design).
    """
    hash_file = session_dir / "dataset_hash.txt"
    if hash_file.exists():
        return hash_file.read_text().strip()
    return "demo"


def register_model(
    session_dir: Path,
    cfg: _DotDict,
    root: Path | None = None,
) -> dict:
    """
    Register a completed training run in the model registry.

    Reads pipeline_meta.json from session_dir to extract the model name,
    AUC, and run metadata. Determines the dataset key (hash or "demo").
    If this is the FIRST version ever registered for this dataset key,
    it is automatically marked active (nothing to compare against).
    Otherwise it is added as a new, non-active version — promotion is
    a separate explicit step via promote_version().

    Args:
        session_dir: Path to the completed session directory. Must
                     contain pipeline_meta.json.
        cfg:         Project configuration object.
        root:        Project root path. Defaults to the registry module's
                     own parent.parent.parent if not provided.

    Returns:
        dict: The registry entry that was just added.

    Raises:
        FileNotFoundError: If pipeline_meta.json does not exist in session_dir.
    """
    if not cfg.registry.enabled:
        logger.info("Registry disabled in config — skipping registration")
        return {}

    if root is None:
        root = Path(__file__).parent.parent.parent

    meta_path = session_dir / "pipeline_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"pipeline_meta.json not found in {session_dir}")

    with open(meta_path) as f:
        meta = json.load(f)

    dataset_key = _dataset_key_for_session(session_dir)

    entry = {
        "session_dir": str(session_dir),
        "model_name": meta.get("best_model", "unknown"),
        "auc": meta.get("best_auc", 0.0),
        "registered_at": datetime.now().isoformat(),
        "quick_mode": meta.get("quick_mode", True),
        "n_train": meta.get("n_train", 0),
        "n_test": meta.get("n_test", 0),
        "promoted": False,
    }

    registry = _load_registry(cfg, root)
    if dataset_key not in registry["datasets"]:
        registry["datasets"][dataset_key] = {"active_session": None, "versions": []}

    is_first_version = len(registry["datasets"][dataset_key]["versions"]) == 0
    registry["datasets"][dataset_key]["versions"].append(entry)

    if is_first_version:
        entry["promoted"] = True
        registry["datasets"][dataset_key]["active_session"] = str(session_dir)
        logger.info(
            f"Registered FIRST version for dataset_key={dataset_key[:12]}... "
            f"— auto-activated (AUC {entry['auc']:.4f})"
        )
    else:
        logger.info(
            f"Registered new version for dataset_key={dataset_key[:12]}... "
            f"AUC {entry['auc']:.4f} (not yet promoted — "
            f"{len(registry['datasets'][dataset_key]['versions'])} total versions)"
        )

    _save_registry(registry, cfg, root)
    return entry


def compare_to_active(
    new_auc: float,
    dataset_key: str,
    cfg: _DotDict,
    root: Path | None = None,
) -> dict:
    """
    Compare a candidate AUC against the currently active version's AUC
    for a given dataset key.

    Args:
        new_auc:     AUC of the candidate (newly trained) model.
        dataset_key: Dataset hash, or "demo".
        cfg:         Project configuration object.
        root:        Project root path.

    Returns:
        dict with:
            has_active        — bool, whether an active version exists yet
            active_auc        — float | None
            new_auc           — float (echoed back)
            improvement       — float, new_auc - active_auc (0.0 if no active version)
            recommend_promote — bool, True if improvement >= cfg.registry.promotion_auc_margin
    """
    if root is None:
        root = Path(__file__).parent.parent.parent

    registry = _load_registry(cfg, root)
    dataset_entry = registry["datasets"].get(dataset_key)

    if dataset_entry is None or dataset_entry.get("active_session") is None:
        return {
            "has_active": False,
            "active_auc": None,
            "new_auc": new_auc,
            "improvement": 0.0,
            "recommend_promote": True,  # nothing active yet — any model can become active
        }

    active_session_dir = dataset_entry["active_session"]
    active_version = next(
        (v for v in dataset_entry["versions"] if v["session_dir"] == active_session_dir),
        None,
    )
    active_auc = active_version["auc"] if active_version else None

    if active_auc is None:
        improvement = 0.0
        recommend = True
    else:
        improvement = new_auc - active_auc
        recommend = improvement >= cfg.registry.promotion_auc_margin

    return {
        "has_active": True,
        "active_auc": active_auc,
        "new_auc": new_auc,
        "improvement": improvement,
        "recommend_promote": recommend,
    }


def promote_version(
    session_dir: str,
    dataset_key: str,
    cfg: _DotDict,
    root: Path | None = None,
) -> bool:
    """
    Explicitly mark a session as the active version for a dataset key.

    Args:
        session_dir: The session_dir string (as stored in registry entries)
                     to promote.
        dataset_key: Dataset hash, or "demo".
        cfg:         Project configuration object.
        root:        Project root path.

    Returns:
        bool: True if promotion succeeded (session_dir found in registry
              for this dataset_key), False otherwise.
    """
    if root is None:
        root = Path(__file__).parent.parent.parent

    registry = _load_registry(cfg, root)
    dataset_entry = registry["datasets"].get(dataset_key)
    if dataset_entry is None:
        logger.warning(f"promote_version: dataset_key {dataset_key[:12]}... not found in registry")
        return False

    matching = [v for v in dataset_entry["versions"] if v["session_dir"] == session_dir]
    if not matching:
        logger.warning(f"promote_version: session_dir {session_dir} not found for this dataset_key")
        return False

    for v in dataset_entry["versions"]:
        v["promoted"] = (v["session_dir"] == session_dir)
    dataset_entry["active_session"] = session_dir

    _save_registry(registry, cfg, root)
    logger.info(f"Promoted {session_dir} to active for dataset_key={dataset_key[:12]}...")
    return True


def get_version_history(
    dataset_key: str,
    cfg: _DotDict,
    root: Path | None = None,
) -> list[dict]:
    """
    Return all registered versions for a dataset key, sorted newest-first.

    Args:
        dataset_key: Dataset hash, or "demo".
        cfg:         Project configuration object.
        root:        Project root path.

    Returns:
        list[dict]: Version entries, newest registered_at first. Empty
                    list if the dataset_key has no registered versions.
    """
    if root is None:
        root = Path(__file__).parent.parent.parent

    registry = _load_registry(cfg, root)
    dataset_entry = registry["datasets"].get(dataset_key)
    if dataset_entry is None:
        return []
    return sorted(
        dataset_entry["versions"],
        key=lambda v: v["registered_at"],
        reverse=True,
    )


def get_dataset_key_for_path(data_path: str | None, session_dir: Path) -> str:
    """
    Public helper mirroring _dataset_key_for_session for use outside this
    module (e.g., from pipeline.py, which already has data_path available
    and may call this before or after dataset_hash.txt is written).

    Args:
        data_path:   Original path to the uploaded/demo CSV, or None.
        session_dir: The session directory (used to read dataset_hash.txt
                     if it exists, as the authoritative source).

    Returns:
        str: dataset hash if dataset_hash.txt exists in session_dir,
             else "demo".
    """
    return _dataset_key_for_session(session_dir)
