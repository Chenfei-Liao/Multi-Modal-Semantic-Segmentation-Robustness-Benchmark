#!/usr/bin/env python3
"""Backward-compatible RMM evaluation entrypoint (delegates to unified mmss_bench CLI)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmss_bench.cli import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli(default_modes=["rmm"])
