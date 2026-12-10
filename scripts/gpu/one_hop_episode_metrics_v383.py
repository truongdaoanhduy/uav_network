"""Bounded CPU summaries captured from terminal worlds before reset."""
from __future__ import annotations
import numpy as np

def new_episode_state(envs):
    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])

def capture_completed_episodes(world,reward,state):
    b=world.buffers
    returns=np.asarray(state['returns'],dtype=np.float64)+reward.detach().cpu().numpy()
    done=b['done'].numpy().astype(bool)
    for e in np.flatnonzero(done):
        targets=int(b['truth'].numpy()[e].sum())
        tp=int(b['gcs_tp'].numpy()[e].sum())
        record=dict(world=int(e),episode_id=int(b['episode_id'].numpy()[e]),
            length_steps=int(b['episode_step'].numpy()[e]),
            return_=float(returns[e]),gcs_true_positives=tp,
            gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
            target_coverage=tp/targets if targets else None,
            termination_reason=int(b['termination_reason'].numpy()[e]),
            terminated=bool(b['terminated'].numpy()[e]),truncated=bool(b['truncated'].numpy()[e]))
        record['return']=record.pop('return_')
        state['episodes']+=1
        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
            if record[key] is not None:
                state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                # Coverage has no sample if a world contains no targets;
                # other metrics have one sample per completed episode.
                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
        reason=str(record['termination_reason'])
        state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
        state['recent'].append(record)
        state['recent']=state['recent'][-32:]
        returns[e]=0.0
    state['returns']=returns.tolist()

def episode_summary(state):
    n=state['episodes']
    return dict(episodes=n,
        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
        termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
        scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
