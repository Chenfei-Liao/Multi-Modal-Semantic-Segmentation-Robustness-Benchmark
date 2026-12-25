#!/usr/bin/env python3
"""Unified CLI entrypoint for MMSS-Bench.

Examples:
    # Run EMM + RMM + NM in one command
    python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode all

    # Run EMM only on multi-GPU via torchrun
    torchrun --nproc_per_node=4 tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode emm

    # Run RMM with custom missing ratios and seed
    python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode rmm --rmm-ratios 0.75 0.5 0.25 --seed 42

    # Run NM at low/mid/high noise levels
    python tools/evaluate.py --cfg configs/deliver_rgbdel.yaml --mode nm --nm-levels low mid high
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmss_bench.cli import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli()
