"""
utils/logger.py
---------------
Centralised logging utility.
Provides a pre-configured logger that writes structured messages to both
stdout and a rotating log file under outputs/.
"""

import logging
import sys
from pathlib import Path

from utils.config import OUTPUTS_DIR

_LOG_FILE: Path = OUTPUTS_DIR / "pipeline.log"


def get_logger(name: str = "credit_risk") -> logging.Logger:
    """
    Return a named logger configured with a console handler and a
    file handler.  Calling this function multiple times with the same
    *name* returns the same logger instance (idempotent).

    Parameters
    ----------
    name : str
        Logger name (default ``"credit_risk"``).

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on repeated imports
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Console handler ───────────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    # ── File handler ──────────────────────────────────────────────────────────
    file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
