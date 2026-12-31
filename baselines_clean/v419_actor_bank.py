"""V419 immutable actor-only snapshot bank for deferred paired Val100/Test1000.

Source-canonical MATD3/MASAC actor weights only. NOT a full-session checkpoint.
Before resuming a full-session checkpoint, snapshots newer than that saved
training step are quarantined (if and only if the bank was not finalized).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch

from baselines_clean.contact_config_v421 import ContactRuleConfigV421

SCHEMA = 'V419_DEFERRED_ACTOR_BANK_1'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda:f.read(1<<20),b''):
            h.update(piece)
    return h.hexdigest()


def expected_steps(end: int, stride: int) -> list[int]:
    if type(end) is not int or end<0 or type(stride) is not int or stride<1:
        raise ValueError('Invalid actor snapshot step/stride')
    steps=list(range(0,end+1,stride))
    if steps[-1]!=end:
        steps.append(end)
    return steps


def _fsync_dir(directory:Path)->None:
    try:
        fd=os.open(str(directory),os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    except OSError:
        pass


def _atomic_json(path:Path,data:dict)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    payload=(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
    try:
        with tmp.open('wb') as f:
            f.write(payload); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
        _fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def read_bank(root:Path,*,verify_files:bool=True,require_complete:bool=True)->dict:
    root=Path(root)
    bank=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    ContactRuleConfigV421(contact_rule=bank.get('contact_rule','v420'))
    if bank.get('schema')!=SCHEMA:
        raise ValueError('Unsupported V419 actor bank schema')
    if require_complete and not bank.get('complete'):
        raise ValueError('Actor bank incomplete: finish training before deferred evaluation')
    steps=[int(x['vector_step']) for x in bank['snapshots']]
    if steps and steps != sorted(set(steps)):
        raise ValueError('Nonmonotone actor bank history')
    if require_complete and steps!=expected_steps(int(bank['final_step']),int(bank['stride'])):
        raise ValueError('Missing expected periodic/final actor snapshots')
    root_resolved=root.resolve()
    for s in bank['snapshots']:
        expected_name=f"actor_step{int(s['vector_step']):08d}.pt"
        path=root/s['file']
        if (s['file']!=expected_name or path.parent!=root or path.is_symlink()
                or path.resolve().parent!=root_resolved):
            raise ValueError('Unexpected actor bank path')
        if verify_files and (not path.is_file() or sha256_file(path)!=s['sha256']
                             or path.stat().st_size!=s['bytes']):
            raise ValueError(f'Actor snapshot SHA256/size mismatch at step {s["vector_step"]}')
    return bank


class V419ActorBank:
    def __init__(self,root:Path,*,algo:str,seed:int,train_envs:int,stride:int,
                 horizon:int,obs_dim:int,cont_dim:int,disc_dim:int,
                 tau:float,xy_geometry:str,share_param:bool,
                 source_digest:str,resume_step:int|None=None,pre_tanh_reg:float=0.,contact_rule:str="v420"):
        if algo not in ('matd3','masac','maddpg','mappo','facmac') or isinstance(seed,bool) or not isinstance(seed,int) or seed<0 or train_envs<=0 or stride<=0:
            raise ValueError('V419 actor bank requires MATD3/MASAC/MADDPG/MAPPO/FACMAC, non-negative int seed, valid envs/stride')
        from baselines_clean.pre_tanh_regularization_v420 import validate_pre_tanh_reg
        coefficient=validate_pre_tanh_reg(pre_tanh_reg)
        contact_rule=ContactRuleConfigV421(contact_rule=contact_rule).contact_rule
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.meta=dict(schema=SCHEMA,algo=algo,seed=int(seed),train_envs=int(train_envs),
            stride=int(stride),horizon=int(horizon),obs_dim=int(obs_dim),
            cont_dim=int(cont_dim),disc_dim=int(disc_dim),tau=float(tau),
            xy_geometry=str(xy_geometry),share_param=bool(share_param),
            source_digest=str(source_digest))
        if coefficient>0:self.meta['pre_tanh_reg']=coefficient
        if contact_rule!='v420':self.meta['contact_rule']=contact_rule
        mf=self.root/'manifest.json'
        if resume_step is None:
            if mf.exists() or any(self.root.iterdir()):
                raise FileExistsError('Refusing to overwrite existing actor bank; resume or choose new run folder')
            self.manifest={**self.meta,'snapshots':[],'complete':False,'final_step':None}
            _atomic_json(mf,self.manifest)
        else:
            if isinstance(resume_step,bool) or not isinstance(resume_step,int) or resume_step<0:
                raise ValueError('Actor bank resume_step must be a non-negative integer')
            step=int(resume_step)
            self.manifest=read_bank(self.root,require_complete=False)
            if self.manifest.get('contact_rule','v420')!=contact_rule:
                raise ValueError('Actor bank training contract mismatch: contact_rule')
            if float(self.manifest.get('pre_tanh_reg',0.))!=coefficient:
                raise ValueError('Actor bank training contract mismatch: pre_tanh_reg')
            for key,v in self.meta.items():
                if self.manifest.get(key)!=v:
                    raise ValueError(f'Actor bank training contract mismatch: {key}')
            if self.manifest['complete']:
                raise ValueError('Cannot overwrite a FINALIZED actor bank during training resume')
            previous=[x for x in self.manifest['snapshots'] if x['vector_step']<=step]
            if [x['vector_step'] for x in previous]!=list(range(0,step+1,stride)):
                raise ValueError('Actor bank missing snapshots before resume checkpoint')
            future=[x for x in self.manifest['snapshots'] if x['vector_step']>step]
            keep={x['file'] for x in previous}
            orphaned=sorted(p for p in self.root.glob('actor_step*.pt') if p.name not in keep)
            if future or orphaned:
                # Commit truncated manifest BEFORE moving superseded files so a crash
                # cannot leave manifest.json pointing to already-quarantined snapshots.
                next_manifest={**self.manifest,'snapshots':previous}
                _atomic_json(mf,next_manifest)
                self.manifest=next_manifest
                q=self.root/f'orphaned_after_resume_at_{step:08d}_{uuid4().hex[:8]}'
                q.mkdir()
                for path in orphaned:path.replace(q/path.name)
                _atomic_json(q/'quarantine.json',{'checkpoint_step':step,'superseded_snapshots':future,
                    'unmanifested_files':[p.name for p in orphaned if p.name not in {x['file'] for x in future}]})

    def capture(self,agent:Any,*,step:int,updates:int,completed_episodes:int,
                final:bool=False)->bool:
        if self.manifest['complete']:
            raise ValueError('Cannot append to finalized actor bank')
        if step<0 or updates<0 or completed_episodes<0:
            raise ValueError('Invalid actor snapshot counters')
        if step%self.meta['stride']!=0 and not final:
            return False
        recs=self.manifest['snapshots']
        if recs and step==recs[-1]['vector_step']:
            if not final:
                raise ValueError('Duplicate actor capture')
            next_manifest={**self.manifest,'complete':True,'final_step':int(step)}
            _atomic_json(self.root/'manifest.json',next_manifest)
            self.manifest=next_manifest
            return False
        expected=list(range(0,step+1,self.meta['stride']))
        expected=[x for x in expected if x<step]
        if [x['vector_step'] for x in recs]!=expected:
            raise ValueError('Actor snapshot cadence gap or nonmonotonic step')
        if (int(agent.obs_dim)!=self.meta['obs_dim'] or
            int(agent.cont_dim)!=self.meta['cont_dim'] or
            int(agent.disc_dim)!=self.meta['disc_dim'] or
            asdict(agent.cfg).get('tau')!=self.meta['tau']):
            raise ValueError('Actor snapshot architecture/tau mismatch')
        if float(getattr(agent.cfg,'pre_tanh_reg',0.))!=float(self.meta.get('pre_tanh_reg',0.)):
            raise ValueError('Actor snapshot pre_tanh_reg mismatch')
        sd={k:v.detach().to(device='cpu',copy=True).contiguous()
            for k,v in agent.actor.state_dict().items()}
        if not sd or any(not bool(torch.isfinite(t).all()) for t in sd.values()):
            raise ValueError('Empty/nonfinite actor weights')
        name=f'actor_step{step:08d}.pt'
        target=self.root/name
        if target.exists():
            raise FileExistsError('Actor snapshot file already exists: corruption/interrupted commit')
        payload=dict(**self.meta,vector_step=int(step),
                     optimizer_updates=int(updates),completed_episodes=int(completed_episodes),
                     actor_state=sd)
        payload['schema']='V419_ACTOR_ONLY_1'
        tmp=self.root/(name+'.'+uuid4().hex+'.tmp')
        try:
            # Passing an opened file gives a stable PyTorch ZIP root name
            # instead of serializing a random .tmp basename into the archive.
            with tmp.open('wb') as stream:
                torch.save(payload,stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp,target)
            _fsync_dir(self.root)
        finally:
            tmp.unlink(missing_ok=True)
        entry=dict(file=name,vector_step=int(step),
                   transitions=int(step)*self.meta['train_envs'],
                   optimizer_updates=int(updates),completed_episodes=int(completed_episodes),
                   sha256=sha256_file(target),bytes=target.stat().st_size)
        next_manifest={**self.manifest,'snapshots':[*recs,entry]}
        if final:
            next_manifest['complete']=True
            next_manifest['final_step']=int(step)
        _atomic_json(self.root/'manifest.json',next_manifest)
        self.manifest=next_manifest
        return True
