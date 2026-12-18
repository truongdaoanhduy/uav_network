"""Restoration supports large unknown-size frames without accepting broken frames."""
import hashlib
import json
import pytest
import zstandard as zstd
from baselines_clean.log_restore_v421 import restore_verified_files


def restore(tmp_path, payload):
    name = "compressed_json/complete.json.zst"
    manifest = dict(schema="V421_HF_ARCHIVE_MANIFEST_1",
                    files={name: hashlib.sha256(payload).hexdigest()})
    dest = tmp_path/"restored"
    restore_verified_files(manifest, lambda _: payload, dest)
    return dest


@pytest.mark.parametrize("write_size", [True, False])
def test_restore_json_larger_than_64mib_with_or_without_frame_content_size(tmp_path, write_size):
    # Whitespace makes a valid >64 MiB JSON document without a huge parsed object.
    raw = b" "*(65*1024*1024) + b'{"complete":true}'
    payload = zstd.ZstdCompressor(write_content_size=write_size, write_checksum=True).compress(raw)
    dest = restore(tmp_path, payload)
    path = dest/"complete.json"
    assert path.stat().st_size == len(raw)
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(raw).digest()
    assert json.loads(path.read_bytes()) == {"complete": True}


@pytest.mark.parametrize("suffix", ["truncated_checksum", "trailing_bytes", "second_frame"])
def test_restore_rejects_incomplete_or_ambiguous_json_frames_atomically(tmp_path, suffix):
    payload = zstd.ZstdCompressor(write_checksum=True).compress(b'{"complete":true}')
    if suffix == "truncated_checksum":
        payload = payload[:-1]
    elif suffix == "trailing_bytes":
        payload += b"garbage"
    else:
        payload += zstd.ZstdCompressor().compress(b'{}')
    with pytest.raises((ValueError, zstd.ZstdError)):
        restore(tmp_path, payload)
    assert not (tmp_path/"restored").exists()
