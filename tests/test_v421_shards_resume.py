"""A compressed-only journal is still part of a resumed run's history."""
from types import SimpleNamespace

import pytest

from baselines_clean.compressed_journal_v420 import compact_journal
from baselines_clean.journal_v420 import append_records, read_jsonl_lines
from baselines_clean.resume_outputs_v420 import prepare_resume_outputs_v420


@pytest.mark.parametrize('keep_tail', [False, True])
def test_resume_copies_archived_history_with_or_without_live_tail(tmp_path, keep_tail):
    source = tmp_path / 'source'
    source.mkdir()
    checkpoint = source / 'session.pt'
    checkpoint.write_bytes(b'checkpoint identity')
    path = source / 'training_diagnostics.jsonl'
    append_records(path, [{'step': 1, 'value': 2}])
    compact_journal(path, minimum_bytes=1, force=True)
    if keep_tail:
        append_records(path, [{'step': 2, 'value': 3}])
    else:
        path.unlink()
    # Unknown names, including credential-like files, are outside the copy list.
    (source / 'private_credentials.jsonl').write_text('{"secret":"test-only"}\n')
    destination = tmp_path / 'resumed'
    args = SimpleNamespace(checkpoint_dir=destination)
    prepare_resume_outputs_v420(args, checkpoint, step=2)
    assert read_jsonl_lines(destination / path.name) == read_jsonl_lines(path)
    assert not (destination / 'private_credentials.jsonl').exists()
    assert path.exists() == keep_tail
