"""Regression guard for D1-C16/D6-C02: Python 3.11 f-string quote reuse.

This is a focused lexical compatibility guard for the precise diagnostic line.
It does NOT replace running an actual Python 3.11 interpreter in CI.
"""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts/gpu/train_one_hop_power_v365.py"


def test_v379_negative_energy_diagnostic_uses_py311_compatible_quotes():
    source = TRAINER.read_text(encoding="utf-8")
    line = next(
        line for line in source.splitlines()
        if "raise RuntimeError(" in line and "V373 negative energy:" in line
    )

    match = re.search(r"raise RuntimeError\(f(['\"])", line)
    assert match, "negative energy diagnostic must remain an f-string"
    outer_quote = match.group(1)

    replacement_expressions = re.findall(r"\{([^{}]+)\}", line)
    assert replacement_expressions
    assert all(
        outer_quote not in expression for expression in replacement_expressions
    ), "same quote reused inside a replacement expression; invalid in Python <3.12"

    for field in ("over=", "blocked=", "failed=", "done="):
        assert field in line, f"diagnostic lost {field}"

    # The project interpreter may be 3.12+, so this is only a current parse check.
    ast.parse(source, filename=str(TRAINER))
