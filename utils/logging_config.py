"""
Centralized logging setup for the CLI.

Each phase gets its own logger (logging.getLogger("phase0"), etc.) so the
console output stays visually close to the old hand-typed "[phase0] ..."
convention - the logger's name IS the bracket prefix now, via the
formatter, instead of being retyped into every f-string. Configuring the
real root logger here is deliberate and fine: cli.py is an application
entry point, not a library other code imports, so there's no risk of this
clobbering some other project's logging config.

Console shows INFO+ by default, DEBUG+ with --debug. If a log file is
configured, it always gets full DEBUG-level detail with timestamps
regardless of the console level - so `--debug` controls what you see
live, not what gets recorded for later.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

CONSOLE_FORMAT = "[%(name)s] %(message)s"
FILE_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s] %(message)s"

_configured = False


def setup_logging(debug: bool = False, log_file: Optional[str] = None) -> None:
    """Call once, at CLI startup (see cli.py main()). Safe to call more than
    once - e.g. across multiple tests in one process - only the first call
    actually attaches handlers."""
    global _configured
    if _configured:
        return
    _configured = True

    level = logging.DEBUG if debug else logging.INFO
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # handlers below do their own filtering

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(CONSOLE_FORMAT))
    console.setLevel(level)
    root.addHandler(console)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(FILE_FORMAT))
        file_handler.setLevel(logging.DEBUG)
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """name is typically 'phase0' / 'phase1' / 'phase2' / 'phase3' / 'cli' -
    whatever should show up as the bracketed prefix in console output."""
    return logging.getLogger(name)