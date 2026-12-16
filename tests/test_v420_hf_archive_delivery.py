from types import SimpleNamespace
import json
from baselines_clean.journal_v420 import append_records,read_jsonl_lines
from baselines_clean.log_archiver_v420 import LogArchiverV420


class API:
    def __init__(self):self.commits=[];self.fail=True
    def create_repo(self,**kwargs):assert kwargs['private'] and kwargs['repo_type']=='dataset'
    def repo_info(self,**kwargs):return SimpleNamespace(private=True)
    def create_commit(self,**kwargs):
        if self.fail:raise ConnectionError('offline')
        self.commits.append(kwargs);return SimpleNamespace(oid='abc123')


def test_failed_batch_preserves_offsets_and_retry_uploads_all_shards_once(tmp_path):
    api=API();now=[1000.]
    for name in ('training_diagnostics.jsonl','fig10_training_windows.jsonl'):
        append_records(tmp_path/name,[{'step':i,'reward':1.25} for i in range(100)])
    archiver=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api,
                           minimum_bytes=1,clock=lambda:now[0])
    # Close worker first: it compacts and its initial network failure is durable.
    state=archiver.close()
    assert state['status']=='RETRY_PENDING' and not state['files']
    assert len(read_jsonl_lines(tmp_path/'training_diagnostics.jsonl'))==100
    api.fail=False;now[0]+=10
    archiver.process(force=True)
    assert len(api.commits)==1
    assert len(api.commits[0]['operations'])==6  # 2x (Zstd + Parquet + index)
    assert archiver.state['remote_delivery_confirmed']
    archiver.process(force=True)
    assert len(api.commits)==1
    # A resumed session owns a new namespace; its offsets cannot skip old bytes.
    resumed=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api,minimum_bytes=1)
    resumed.close()
    assert resumed.prefix!=archiver.prefix

def test_close_during_regular_pass_still_forces_a_final_compaction(tmp_path,monkeypatch):
    import threading
    from baselines_clean.compressed_journal_v420 import archive_dir
    path=tmp_path/'fig10_training_windows.jsonl'
    append_records(path,[{'step':2,'value':1.25}])
    entered=threading.Event();release=threading.Event()
    original=LogArchiverV420.process
    def gated(self,*,force=False):
        if not force and not self.stop.is_set():
            entered.set()
            assert release.wait(5),'regular pass was never released'
        return original(self,force=force)
    monkeypatch.setattr(LogArchiverV420,'process',gated)
    archiver=LogArchiverV420(tmp_path,minimum_bytes=8192)
    result={}
    archiver.notify()
    try:
        assert entered.wait(5),'regular pass did not start'
        closer=threading.Thread(target=lambda:result.update(archiver.close(timeout=10)))
        closer.start()
        assert archiver.stop.wait(5)
        release.set();closer.join(12)
        assert not closer.is_alive() and not archiver.thread.is_alive()
        assert (archive_dir(path)/'index.json').is_file()
        assert path.read_bytes()==b''
        assert [json.loads(s) for s in read_jsonl_lines(path)]==[{'step':2,'value':1.25}]
    finally:
        release.set()
        archiver.close(timeout=10)
