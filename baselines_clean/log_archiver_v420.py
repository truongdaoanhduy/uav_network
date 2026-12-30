"""One background CPU worker: compact journals, batch HF commits, retain failures."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
from uuid import uuid4
from baselines_clean.compressed_journal_v420 import compact_journal,archive_dir
from baselines_clean.v419_actor_bank import _atomic_json

JOURNALS=('fig10_training_episodes.jsonl','fig10_training_windows.jsonl',
          'training_diagnostics.jsonl','wandb_pending_scalars.jsonl',
          'validation_snapshots.jsonl','validation_top20_candidates.jsonl')
JSON_FILES=('heldout_test.json','best_validation.json','complete.json','RESUME_LINEAGE.json')


class LogArchiverV420:
    JSON_COMPRESSION_LEVEL = 6
    def __init__(self,root,*,repo_id=None,minimum_bytes=8*1024*1024,
                 upload_interval_s=180,token=None,api=None,clock=time.monotonic,
                 repo_visibility='private',prefix=None):
        if repo_visibility not in ('private','public'):raise ValueError('Invalid HF repository visibility')
        packages = ('zstandard', 'pyarrow') + (('huggingface_hub',) if repo_id else ())
        for package in packages:
            if importlib.util.find_spec(package) is None:
                raise RuntimeError('Compressed logging requires requirements/extras.txt: '+package)
        if minimum_bytes<1 or upload_interval_s<1:raise ValueError('Invalid log archive interval')
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.repo_id=repo_id;self.minimum_bytes=minimum_bytes;self.interval=upload_interval_s
        self.repo_visibility=repo_visibility
        self.token=token;self.api=api;self.clock=clock;self.last_upload=0.;self.next_retry=0.
        self.failure_count=0;self.stop=threading.Event();self.event=threading.Event()
        self.lock=threading.RLock();self.last_compact=self.clock();self.json_hashes={}
        self.flush_interval=min(180.,self.interval)
        self.state_path=self.root/'hf_archive_state_v421.json'
        if self.state_path.exists():
            self.state=json.loads(self.state_path.read_text())
            if (self.state.get('schema')!='V421_LOG_ARCHIVE_SESSION_1'
                    or self.state.get('repo_id')!=repo_id or not isinstance(self.state.get('files'),dict)
                    or self.state.get('repo_visibility','private')!=repo_visibility):
                raise ValueError('Existing log archive contract mismatch')
            self.session=self.state['session'];self.prefix=self.state['prefix']
        else:
            self.session=uuid4().hex
            self.prefix=str(prefix).strip('/') if prefix else ('runs/'+self.root.name+'/'+self.session)
            self.state=dict(schema='V421_LOG_ARCHIVE_SESSION_1',repo_id=repo_id,session=self.session,
                prefix=self.prefix,files={},status='LOCAL',compression='zstd-6-lossless',
                source_parent_run=str(self.root),remote_delivery_confirmed=False,
                repo_visibility=repo_visibility)
            _atomic_json(self.state_path,self.state)
        self.thread=threading.Thread(target=self._worker,name='uav-log-archive',daemon=True)
        self.thread.start()

    def notify(self):self.event.set()

    def _candidates(self,force=False):
        now=self.clock()
        timed_flush=force or now-self.last_compact>=self.flush_interval
        result=[]
        for name in JOURNALS:
            path=self.root/name
            if not path.exists() and not archive_dir(path).exists():continue
            compact_journal(path,minimum_bytes=self.minimum_bytes,force=timed_flush)
            folder=archive_dir(path)
            if folder.exists():
                index=folder/'index.json'
                if index.exists():
                    result.append(index)
                    result.extend(folder/e['file'] for e in json.loads(index.read_text())['shards']
                                  if e['compression']=='zstd')
        if timed_flush:self.last_compact=now
        import zstandard as zstd
        folder=self.root/'compressed_json';folder.mkdir(exist_ok=True)
        for name in JSON_FILES:
            path=self.root/name
            if not path.is_file():continue
            raw=path.read_bytes();json.loads(raw)
            destination=folder/(name+'.zst')
            digest=hashlib.sha256(raw).hexdigest()
            if self.json_hashes.get(name)!=digest or not destination.exists():
                data=zstd.ZstdCompressor(level=self.JSON_COMPRESSION_LEVEL,write_checksum=True).compress(raw)
                from baselines_clean.compressed_journal_v420 import _atomic
                _atomic(destination,data)
                self.json_hashes[name]=digest
            result.append(destination)
        return sorted(result)

    def _upload(self,candidates):
        if not self.repo_id:return
        from huggingface_hub import HfApi,CommitOperationAdd
        if self.api is None:
            self.api=HfApi(token=self.token or os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))
        self.api.create_repo(repo_id=self.repo_id,repo_type='dataset',
                             private=self.repo_visibility=='private',exist_ok=True)
        # Public upload requires the explicit public contract; never change an
        # existing repository's visibility or silently publish a private run.
        info=self.api.repo_info(repo_id=self.repo_id,repo_type='dataset')
        if bool(info.private)!=(self.repo_visibility=='private'):
            raise ValueError('Training log repository visibility differs from explicit contract')
        pending=[]
        for path in candidates:
            relative=path.relative_to(self.root).as_posix()
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if self.state['files'].get(relative)!=digest:pending.append((relative,path,digest))
        for offset in range(0,len(pending),50):
            batch=pending[offset:offset+50]
            # Read immutable bytes once so hash and upload always refer to the same content.
            operations=[];confirmed=[]
            for relative,path,_ in batch:
                data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
                operations.append(CommitOperationAdd(path_in_repo=self.prefix+'/'+relative,path_or_fileobj=data))
                confirmed.append((relative,digest))
            manifest=dict(schema='V421_HF_ARCHIVE_MANIFEST_1',prefix=self.prefix,
                session=self.session,files={**self.state['files'],**dict(confirmed)})
            operations.append(CommitOperationAdd(path_in_repo=self.prefix+'/archive_manifest_v421.json',
                path_or_fileobj=json.dumps(manifest,sort_keys=True).encode()))
            result=self.api.create_commit(repo_id=self.repo_id,repo_type='dataset',operations=operations,
                commit_message=f'V420 log batch {self.session[:8]} ({len(batch)} files)')
            self.state['files'].update(confirmed)
            self.state.update(last_commit=str(getattr(result,'oid','')),remote_delivery_confirmed=True)
            _atomic_json(self.state_path,self.state)

    def process(self,*,force=False):
        with self.lock:return self._process(force=force)

    def _process(self,*,force=False):
        candidates=self._candidates(force=force)
        now=self.clock()
        if self.repo_id and (force or now>=self.next_retry) and (force or now-self.last_upload>=self.interval):
            try:
                self._upload(candidates)
                self.last_upload=now;self.failure_count=0
                self.state.update(status='SYNCED',error_type=None)
            except Exception as error:
                self.failure_count+=1
                delay=min(900.,5.*2**min(self.failure_count-1,8))
                response=getattr(error,'response',None)
                try:delay=max(delay,float(response.headers.get('Retry-After','0')))
                except (AttributeError,TypeError,ValueError):pass
                self.next_retry=now+delay
                self.state.update(status='RETRY_PENDING',error_type=type(error).__name__,
                                  next_retry_after_s=delay,remote_delivery_confirmed=False)
        _atomic_json(self.state_path,self.state)

    def _worker(self):
        while True:
            self.event.wait(timeout=5);self.event.clear()
            # A stop arriving during a regular pass still needs a forced pass.
            closing=self.stop.is_set()
            try:self.process(force=closing)
            except Exception as error:
                with self.lock:
                    self.state.update(status='LOCAL_ARCHIVE_ERROR',error_type=type(error).__name__)
                    _atomic_json(self.state_path,self.state)
            if closing:break

    def close(self,timeout=30):
        self.stop.set();self.event.set();self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            # A timed-out worker retains ownership. Do not race its state write.
            return dict(self.state,status='WORKER_PENDING',remote_delivery_confirmed=False)
        return dict(self.state)
