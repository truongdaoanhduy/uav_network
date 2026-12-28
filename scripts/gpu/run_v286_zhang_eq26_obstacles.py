#!/usr/bin/env python3
"""Retired historical runner; recover the original from Git commit 74f01d4."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.historical_cli_v425 import retired


def main(argv=None):
    return retired(__file__)


if __name__ == '__main__':
    raise SystemExit(main())
