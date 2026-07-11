"""
Universal CSV data loader.

Tries multiple encodings and separators automatically — works with any CSV.
The raw file is never modified.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path
from src.utils.config import _DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)

_ENCODINGS = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"]
_SEPARATORS = [",", ";", "\t", "|"]


def load_raw_data(cfg: _DotDict) -> pd.DataFrame:
    """
    Load a dataset CSV from the path in config.

    Args:
        cfg: Project configuration object from load_config().

    Returns:
        pd.DataFrame: Raw dataset with all original columns intact.

    Raises:
        FileNotFoundError: If the CSV path in config does not exist.
    """
    root = Path(__file__).parent.parent.parent
    path = root / cfg.dataset.path
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Place a customer churn CSV at the path specified in config.yaml."
        )
    return load_csv(str(path))


def load_csv(path: str) -> pd.DataFrame:
    """
    Load any CSV file, auto-detecting encoding and separator.

    Tries combinations of encodings and separators until one succeeds and
    produces a DataFrame with more than 1 column (otherwise the separator
    was wrong).

    Args:
        path: Absolute or relative path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        ValueError: If no encoding/separator combination worked.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"File not found: {path}")

    for encoding in _ENCODINGS:
        for sep in _SEPARATORS:
            try:
                df = pd.read_csv(path, encoding=encoding, sep=sep, low_memory=False)
                if df.shape[1] > 1:
                    logger.info(
                        f"Loaded {path_obj.name}: {df.shape[0]} rows, "
                        f"{df.shape[1]} cols "
                        f"(encoding={encoding}, sep={repr(sep)})"
                    )
                    return df
            except Exception:
                continue

    raise ValueError(
        f"Could not parse {path}. "
        "Ensure the file is a valid CSV with comma, semicolon, tab, or pipe separator."
    )
