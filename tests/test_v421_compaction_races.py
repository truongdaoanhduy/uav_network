"""Concurrent rollback cannot invalidate a compactor; Parquet retains nested data."""
import json
import threading

import pyarrow.parquet as pq
import zstandard as zstd

from baselines_clean.journal_v420 import append_records,read_jsonl_lines,replace_jsonl
from baselines_clean.compressed_journal_v420 import compact_journal,archive_dir


def test_rollback_during_compression_preserves_new_history(tmp_path,monkeypatch):
    path=tmp_path/'training.jsonl'
    append_records(path,[{'step':1},{'step':2}])
    entered=threading.Event();release=threading.Event();errors=[]
    original=zstd.ZstdCompressor
    class GatedCompressor:
        def __init__(self,**kwargs):self.impl=original(**kwargs)
        def compress(self,raw):
            entered.set()
            if not release.wait(10):raise TimeoutError('compressor was not released')
            return self.impl.compress(raw)
    monkeypatch.setattr(zstd,'ZstdCompressor',GatedCompressor)
    def run():
        try:compact_journal(path,force=True)
        except Exception as error:errors.append(error)
    worker=threading.Thread(target=run);worker.start()
    try:
        assert entered.wait(10)
        replace_jsonl(path,[json.dumps({'step':1})])
    finally:
        release.set();worker.join(15)
    assert not worker.is_alive() and not errors,errors
    assert [json.loads(x) for x in read_jsonl_lines(path)]==[{'step':1}]


def test_parquet_preserves_original_json_with_lists_and_nested_records(tmp_path):
    path=tmp_path/'evaluation.jsonl'
    records=[dict(step=1,chunks=[dict(seed=12,worlds=2)],empty=[],
                  metrics={'episode_records':[{'reward':1.25,'optional':None}]})]
    append_records(path,records);raw=path.read_bytes().splitlines()
    compact_journal(path,force=True)
    index=json.loads((archive_dir(path)/'index.json').read_text())['shards'][0]
    table=pq.read_table(archive_dir(path)/index['parquet_file'])
    assert [x.encode() for x in table['__raw_json_v421'].to_pylist()]==raw
