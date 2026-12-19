"""Explicit retirement of unsupported training commands; Git retains the originals."""
from pathlib import Path
import sys


def retired(path):
    print(f'Historical command {Path(path).name} is retired in this release. '
          'Use python -m scripts.presets.selected_v424. '
          'The original implementation is preserved in Git at commit 74f01d4.',
          file=sys.stderr)
    return 2
