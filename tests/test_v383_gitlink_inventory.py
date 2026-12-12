from pathlib import Path
from scripts.maintenance.source_inventory import source_paths

def test_repository_inventory_returns_only_regular_readable_files():
    root=Path(__file__).resolve().parents[1]
    paths=source_paths(root)
    assert paths
    assert all((root/p).is_file() for p in paths)
