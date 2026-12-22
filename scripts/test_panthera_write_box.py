#!/usr/bin/env python3
"""Standalone one-command Panthera-HT writing launcher (no VLM / no camera server needed).

Quickest usage (hand-drag pen tip to touch paper start point, press Enter, and write!):
    conda activate panthera
    python scripts/test_panthera_write_box.py --text "HI 123"
    python scripts/test_panthera_write_box.py --draw-box --text "你好 123"
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
HARNESS_SRC = ROOT / "harness" / "src"
if str(HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(HARNESS_SRC))

from rua_harness.real.panthera.write_demo import main

if __name__ == "__main__":
    raise SystemExit(main())
