import hashlib
import json
from pathlib import Path
import pytest
import pyarrow.parquet as pq
from baselines_clean.journal_v420 import append_records,read_jsonl_lines,replace_jsonl
from baselines_clean.compressed_journal_v420 import compact_journal,archive_dir


def test_compaction_retains_every_byte_and_parquet_keeps_late_columns(tmp_path):
    path=tmp_path/'training_diagnostics.jsonl'
    rows=[{'step':0,'point':{'Training/q1_mean':None}}]+[
        {'step':i,'point':{'Training/q1_mean':1.25,'Training/actor_loss':float(i)}} for i in range(1,100)]
    append_records(path,rows);raw=path.read_bytes()
    files=compact_journal(path,minimum_bytes=1)
    assert path.read_bytes()==b'' and len(files)==1
    assert [json.loads(x) for x in read_jsonl_lines(path)]==rows
    index=json.loads((archive_dir(path)/'index.json').read_text())['shards'][0]
    assert index['raw_sha256']==hashlib.sha256(raw).hexdigest()
    table=pq.read_table(archive_dir(path)/index['parquet_file'])
    assert table.num_rows==100 and 'point.Training/actor_loss' in table.column_names
    append_records(path,[{'step':100}])
    assert len(read_jsonl_lines(path))==101
    # Checkpoint rollback works across compressed history and preserves discarded bytes.
    replace_jsonl(path,read_jsonl_lines(path)[:3])
    assert [json.loads(x)['step'] for x in read_jsonl_lines(path)]==[0,1,2]
    assert list(tmp_path.glob('*.shards.discarded_*'))


def test_pending_rotation_survives_interruption_and_checks_hash(tmp_path,monkeypatch):
    import baselines_clean.compressed_journal_v420 as module
    path=tmp_path/'episodes.jsonl';append_records(path,[{'step':1},{'step':2}])
    original=module._atomic
    def interrupted(target,payload):
        if Path(target)==path:raise OSError('simulated preemption before tail replacement')
        return original(target,payload)
    monkeypatch.setattr(module,'_atomic',interrupted)
    with pytest.raises(OSError):compact_journal(path,minimum_bytes=1)
    monkeypatch.setattr(module,'_atomic',original)
    assert [json.loads(x) for x in read_jsonl_lines(path)]==[{'step':1},{'step':2}]
    compact_journal(path,force=True)
    index=json.loads((archive_dir(path)/'index.json').read_text())
    shard=archive_dir(path)/index['shards'][0]['file'];shard.write_bytes(b'corrupt')
    with pytest.raises(Exception):read_jsonl_lines(path)


@pytest.mark.parametrize('remove_tail',[False,True])
def test_fig10_resume_reads_committed_compressed_episode_and_window_history(tmp_path,remove_tail):
    from tests.test_v419_training_fig10_metrics import _new,_observe
    tracker=_new(tmp_path,log_interval=1)
    _observe(tracker,1,[1,2,3],[1,0,0],[1,0,0],[390,400,400],[0,0,0],[0,0,0])
    tracker.flush(1);state=tracker.state_dict()
    for path in [tracker.episodes_path,tracker.windows_path]:
        compact_journal(path,force=True)
        assert path.read_bytes()==b''
        if remove_tail:path.unlink()
    restored=_new(tmp_path,restored_state=state,start_step=1,log_interval=1)
    assert restored.total_episodes==1
    _observe(restored,2,[1,2,3],[0,1,0],[0,2,0],[400,380,400],[0,0,0],[0,0,0])
    restored.flush(2)
    assert restored.total_episodes==2
    assert len(read_jsonl_lines(restored.episodes_path))==2
    assert len(read_jsonl_lines(restored.windows_path))==2


@pytest.mark.parametrize('operation',['replace','repair'])
def test_archive_retirement_and_tail_publish_recover_as_one_transaction(tmp_path,monkeypatch,operation):
    import baselines_clean.journal_v420 as journal
    path=tmp_path/'diagnostics.jsonl'
    append_records(path,[{'step':1}]);compact_journal(path,force=True)
    append_records(path,[{'step':2}])
    if operation=='repair':
        with path.open('ab') as stream:stream.write(b'{"step":')
    original=journal._replace_jsonl_tail
    def interrupted(*args,**kwargs):raise OSError('preemption at tail publication')
    monkeypatch.setattr(journal,'_replace_jsonl_tail',interrupted)
    with pytest.raises(OSError):
        if operation=='replace':replace_jsonl(path,[json.dumps({'step':1})])
        else:read_jsonl_lines(path,repair_tail=True)
    monkeypatch.setattr(journal,'_replace_jsonl_tail',original)
    rows=[json.loads(x) for x in read_jsonl_lines(path,repair_tail=True)]
    assert rows==[{'step':1}] if operation=='replace' else rows==[{'step':1},{'step':2}]
