#!/usr/bin/env python3
"""V220 EXPERIMENT-ONLY causal interventions on learner.update; frozen original source untouched.

Interventions: reward_zero, terminal_one, critic_frozen, actor_frozen.
The production V157 and original BMM learner source are NEVER modified. All interventions only
via monkeypatch inside this isolated subprocess. V214 read-only action-gradient logging retained.
"""
from __future__ import annotations
import json,os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')]
MODE=os.environ.get('V220_INTERVENTION','control')
ALLOWED=('control','reward_zero','terminal_one','critic_frozen','actor_frozen',
         'critic_action_blind','actor_sgd','critic_frozen_actor_sgd','critic_frozen_adam_eps001','masac_alpha_zero','masac_alpha_zero_critic_frozen')
if MODE not in ALLOWED:raise ValueError('Wrong causal intervention '+MODE)
if os.environ.get('UAV_V218_ACCEL_MODE','0')!='0':
 raise ValueError('V220 requires original velocity-command environment, not V218 delta-v')
if os.environ.get('UAV_V215_DISK_MODE','0')!='0':
 raise ValueError('V220 requires original v157 disk decoder mode0')
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC
import torch
old_update=IndependentBMMMATD3.update
LOG_DIR=Path(os.environ['V214_LOG_DIR'])
assert LOG_DIR.is_dir()

def experimental_update(self,batch):
 # Intervene ONLY on current learner update; never mutate shared replay buffer.
 if MODE in ('reward_zero','terminal_one'):
  modified=dict(batch)
  if MODE=='reward_zero':
   modified['reward']=torch.zeros_like(batch['reward'])
  else:
   modified['terminated']=torch.ones_like(batch['terminated'])
 else:
  modified=batch

 if not getattr(self,'_v220_opt_patched',False):
  if MODE in ('critic_frozen','critic_frozen_actor_sgd','critic_frozen_adam_eps001','actor_frozen'):
   group=self.critic_opts if MODE in ('critic_frozen','critic_frozen_actor_sgd','critic_frozen_adam_eps001','masac_alpha_zero','masac_alpha_zero_critic_frozen') else self.actor_opts
   assert len(group)==self.num_uavs
   for opt in group:
    # No learning in this group. Original initialized critic/actor remain unchanged.
    opt.step=lambda *args,**kwargs:None
  if MODE in ('actor_sgd','critic_frozen_actor_sgd'):
   # EXPERIMENT: SGD only on ACTOR, retain learned/frozen Q and same lr=3e-4.
   self.actor_opts=[torch.optim.SGD(actor.parameters(),lr=0.0003) for actor in self.actors]
  if MODE=='critic_frozen_adam_eps001':
   # DIAGNOSTIC ONLY: same Adam lr=3e-4, but eps increases 1e-8 -> 1e-2.
   # This directly tests whether Adam's scale normalization amplifies tiny Q gradients.
   self.actor_opts=[torch.optim.Adam(actor.parameters(),lr=.0003,eps=.01) for actor in self.actors]
  if MODE=='critic_action_blind':
   # EXPERIMENT: force Q input to ignore action features. Critic train still runs.
   # Keep ALL (Q1,Q2,target Q1,Q2) first-layer action columns exactly zero.
   def zero_action_columns(nets):
    with torch.no_grad():
     for critic in nets:
      critic[0].weight[:,self.state_dim:]=0.
   for nets in (self.critics_q1,self.critics_q2,self.target_q1,self.target_q2):
    zero_action_columns(nets)
   for i,opt in enumerate(self.critic_opts):
    real_step=opt.step
    def clamped_step(*args,_old=real_step,**kwargs):
     result=_old(*args,**kwargs)
     zero_action_columns(self.critics_q1)
     zero_action_columns(self.critics_q2)
     return result
    opt.step=clamped_step
  self._v220_opt_patched=True
 ret=old_update(self,modified)
 if self.updates in (1,2,4,8,16,32,64,96,128,192,256,320,384,448):
  stats=dict(update=self.updates,intervention=MODE,
     original_reward_mean=float(batch['reward'].float().mean()),
     original_reward_std=float(batch['reward'].float().std()),
     sampled_done_fraction=float(batch['terminated'].float().mean()),
     replay_action_component_abs_mean=float(batch['continuous'].float().abs().mean()))
  if MODE=='reward_zero':
   stats['learner_reward_mean']=0.
  if MODE=='terminal_one':
   stats['learner_terminal_fraction']=1.
  with (LOG_DIR/'v220_intervention_trace.jsonl').open('a') as f:
   f.write(json.dumps(stats,sort_keys=True)+'\n')
 return ret
IndependentBMMMATD3.update=experimental_update

masac_original=IndependentBMMMASAC.update
def masac_experimental_update(self,batch):
 if MODE not in ('control','critic_frozen','masac_alpha_zero','masac_alpha_zero_critic_frozen'):
  raise ValueError('MASAC intervention '+MODE+' not supported')
 if MODE in ('critic_frozen','masac_alpha_zero_critic_frozen') and not getattr(self,'_v220_opt_patched',False):
  for opt in self.critic_opts:
   opt.step=lambda *args,**kwargs:None
  self._v220_opt_patched=True
 if MODE in ('masac_alpha_zero','masac_alpha_zero_critic_frozen'):
  with torch.no_grad():self.log_alpha.fill_(-30.)
 out=masac_original(self,batch)
 if self.updates in (1,8,32,64,128,256,448):
  with (LOG_DIR/'v220_masac_entropy_trace.jsonl').open('a') as f:
   f.write(json.dumps(dict(update=self.updates,mode=MODE,alpha=float(self.log_alpha.detach().exp().mean()),
          sampled_reward_mean=float(batch['reward'].float().mean())),sort_keys=True)+'\n')
 return out
IndependentBMMMASAC.update=masac_experimental_update

# The original V214 runner wraps this patched method to capture actual Q/action gradients.
# It does not backprop, optimizer-step, or sample additional replay transitions.
os.environ['V220_INTERVENTION_ACTIVE']=MODE
sys.argv[0]=str(ROOT/'scripts/gpu/v214_observe_runner.py')
runpy.run_path(str(ROOT/'scripts/gpu/v214_observe_runner.py'),run_name='__main__')
