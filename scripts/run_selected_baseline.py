#!/usr/bin/env python3
"""Single entrypoint for the owner-selected V423 CPU diagnostic baseline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.presets.selected_v423 import main

if __name__ == "__main__":
    raise SystemExit(main())
