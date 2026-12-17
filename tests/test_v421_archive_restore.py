"""Restore only hash-verified canonical log bytes; reject unsafe paths."""
import hashlib
import json
import shutil

import pytest

from baselines_clean.journal_v420 import append_records,read_jsonl_lines
from baselines_clean.compressed_journal_v420 import compact_journal,archive_dir


def archive(tmp_path):
    root=tmp_path/'source';root.mkdir()
    path=root/'training_diagnostics.jsonl'
    rows=[dict(step=1,items=[1,None,{'a':3.25}]),dict(step=2)]
    append_records(path,rows);compact_journal(path,force=True)
    files={}
    for p in archive_dir(path).iterdir():
        if p.suffix=='.zst' or p.name=='index.json':files[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(schema='V421_HF_ARCHIVE_MANIFEST_1',files=files)
    return root,manifest,rows


def test_local_restore_preserves_all_original_records(tmp_path):
    from baselines_clean.log_restore_v421 import restore_verified_files
    root,manifest,rows=archive(tmp_path)
    destination=tmp_path/'restored'
    report=restore_verified_files(manifest,lambda name:(root/name).read_bytes(),destination)
    assert report['journal_records']==2
    assert [json.loads(x) for x in read_jsonl_lines(destination/'training_diagnostics.jsonl')]==rows


@pytest.mark.parametrize('corruption',['payload','path','raw_hash'])
def test_restore_failure_never_publishes_partial_output(tmp_path,corruption):
    from baselines_clean.log_restore_v421 import restore_verified_files
    root,manifest,_=archive(tmp_path)
    if corruption=='payload':
        p=next(archive_dir(root/'training_diagnostics.jsonl').glob('*.zst'));p.write_bytes(b'broken')
    elif corruption=='path':manifest['files']['../outside']=hashlib.sha256(b'no').hexdigest()
    else:
        p=archive_dir(root/'training_diagnostics.jsonl')/'index.json'
        index=json.loads(p.read_text());index['shards'][0]['raw_sha256']='0'*64
        p.write_text(json.dumps(index));manifest['files'][p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    destination=tmp_path/'restored'
    with pytest.raises(ValueError):restore_verified_files(manifest,lambda name:(root/name).read_bytes(),destination)
    assert not destination.exists()
