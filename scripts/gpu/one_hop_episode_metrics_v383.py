"""Bounded CPU summaries captured from terminal worlds before reset."""
from __future__ import annotations
import numpy as np
import torch
import warp as wp

def new_episode_state(envs):
    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])

def capture_completed_episodes(world,reward,state):
    b=world.buffers
    # Upgrade V385 checkpoint state before incrementing episodes. Its old
    # totals had no per-metric denominators; use the complete recent history
    # when available, otherwise preserve the V385 (episode) denominator and
    # flag the unresolvable historical coverage-count ambiguity explicitly.
    if 'counts' not in state:
        episodes=int(state.get('episodes',0))
        recent=state.get('recent',[])
        state['counts']={key:(sum(x.get('target_coverage') is not None for x in recent)
            if key=='target_coverage' and len(recent)==episodes else episodes)
            for key in state.get('totals',{})}
        if len(recent)!=episodes and 'target_coverage' in state.get('totals',{}):
            state['legacy_coverage_count_approximate']=True
    # Keep return accumulator on the World device; on nonterminal CUDA steps
    # there are no host copies or per-world Python loops at all.
    b_done=b['done']
    done_t=(wp.to_torch(b_done).bool() if isinstance(b_done,wp.array)
            else torch.as_tensor(b_done.numpy(),dtype=torch.bool))
    ret=state.get('_returns_t')
    if ret is None:
        ret=torch.as_tensor(state['returns'],dtype=torch.float64,device=done_t.device)
    else:
        ret=ret.to(done_t.device)
    ret=ret+reward.detach().to(device=done_t.device,dtype=ret.dtype)
    if not bool(done_t.any()):
        if done_t.device.type=='cpu':
            state['returns']=ret.tolist()
            state.pop('_returns_t',None)
        else:state['_returns_t']=ret
        return
    # One read per buffer for the whole E-vector, regardless of N_done.
    tp_key=('gcs_tp_active' if getattr(getattr(world,'params',None),'enable_tp_unlatch',False) else 'gcs_tp')
    fields=('truth',tp_key,'gcs_fp_ever','episode_id','episode_step',
            'termination_reason','terminated','truncated')
    if isinstance(b_done,wp.array):
        ts=[wp.to_torch(b[k]) for k in fields]
    else:
        ts=[torch.as_tensor(b[k].numpy()) for k in fields]
    truth,tp,fp,ep,steps,reason,terminated,truncated=ts
    # All gathered columns are moved to host in one contiguous transfer.
    packed=torch.stack((torch.arange(done_t.numel(),device=done_t.device),
        ep.long(),steps.long(),ret,
        truth.sum(dim=1).long(),tp.sum(dim=1).long(),fp.sum(dim=1).long(),
        reason.long(),terminated.long(),truncated.long()),dim=1)
    rows=packed[done_t].detach().cpu().numpy()
    for v in rows:
        e,episode_id,length,return_value,targets,true_positives,false_positives,why,term,trunc=v
        record=dict(world=int(e),episode_id=int(episode_id),
            length_steps=int(length),return_=float(return_value),
            gcs_true_positives=int(true_positives),
            gcs_false_positives=int(false_positives),
            target_coverage=float(true_positives)/float(targets) if targets else None,
            termination_reason=int(why),terminated=bool(term),truncated=bool(trunc))
        record['return']=record.pop('return_')
        state['episodes']+=1
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                # Coverage has no sample if a world contains no targets;
                # other metrics have one sample per completed episode.
                counts=state.setdefault('counts',{})
                counts[key]=counts.get(key,0)+1
        reason=str(record['termination_reason'])
        state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
        state['recent'].append(record)
        state['recent']=state['recent'][-32:]
    ret=ret.clone()
    ret[done_t]=0.0
    if ret.device.type=='cpu':
        state['returns']=ret.tolist()
        state.pop('_returns_t',None)
    else:state['_returns_t']=ret

def episode_summary(state):
    n=state['episodes']
    counts=state.get('counts',{})
    keys=('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')
    means={}
    for key in keys:
        denom=counts.get(key,0 if key=='target_coverage' and key not in state['totals'] else n)
        means['mean_'+key]=state['totals'].get(key,0.0)/denom if denom>0 else None
    return dict(episodes=n,
        **means,legacy_coverage_count_approximate=bool(state.get('legacy_coverage_count_approximate',False)),
        termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
        scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
