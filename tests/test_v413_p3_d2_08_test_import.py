"""D2-08: tests must not rely on pytest adding tests/ as top-level sys.path."""
from pathlib import Path
def test_v406_domain2_tests_use_package_imports():
    source=(Path(__file__).resolve().parent/"test_v406_d2_04_to_11.py").read_text()
    assert "from test_v400_domain2_verified import" not in source
    assert "from tests.test_v400_domain2_verified import _ledger_world" in source
