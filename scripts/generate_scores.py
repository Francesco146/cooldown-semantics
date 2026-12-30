#!/usr/bin/env python3
"""Regenerate the twelve baseline score arrays from authorized iTrust records."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from cooldown_semantics.detectors.baseline_scores import main

if __name__ == "__main__":
    raise SystemExit(main())
