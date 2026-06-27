"""
Centralised logging for the Customer Churn Prediction System.

All modules obtain a logger via get_logger(__name__). Logs are written
to both the console and logs/pipeline.log for full traceability.
"""

import logging
from pathlib import Path
from src.utils.config import load_config


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger that writes to console and log file.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        logging.Logger: Configured logger instance.
    """
    cfg = load_config()
    log_dir = Path(__file__).parent.parent.parent / cfg.paths.logs
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
        )
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        fh = logging.FileHandler(log_dir / "pipeline.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
