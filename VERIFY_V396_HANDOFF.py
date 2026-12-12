"""Verify this extracted handoff tree, or the portable ZIP passed as argv[1]."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import zipfile


def main():
    if len(sys.argv) > 1:
        with zipfile.ZipFile(sys.argv[1]) as archive:
            assert archive.testzip() is None, "ZIP CRC failure"
            assert len(archive.namelist()) == len(set(archive.namelist())), "Duplicate entry"
            for name in archive.namelist():
                path = Path(name)
                assert not path.is_absolute() and ".." not in path.parts, name
            manifest = json.loads(archive.read("SOURCE_SHA256_MANIFEST.json"))
            for name, expected in manifest.items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected, name
            print("ZIP_CRC_AND_MANIFEST_PASS", len(manifest), "hashed files")
    else:
        root = Path(__file__).resolve().parent
        manifest = json.loads((root / "SOURCE_SHA256_MANIFEST.json").read_text())
        for name, expected in manifest.items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
        print("EXTRACTED_MANIFEST_PASS", len(manifest), "hashed files")


if __name__ == "__main__":
    main()
