#!/usr/bin/env python3
"""GPU V229 exact measured MATD3/MASAC/optimizer layerwise charts."""
import json,pathlib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=pathlib.Path('/workspace/v229_vanilla_rootcause')
PREV=pathlib.Path('/workspace/v228_tanh_gpu_trials')
FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
cases={
 'MATD3 vanilla Adam (3e-4)':PREV/'raw_E256_R65536_T240/v228_actor_layers_replay_fixed.jsonl',
 'MATD3 LR 1e-4':ROOT/'matd3_adam1e4_U4_T240/v228_actor_layers_replay_fixed.jsonl',
 'MATD3 LR 5e-5':ROOT/'matd3_adam5e5_U4_T240/v228_actor_layers_replay_fixed.jsonl',
 'MATD3 policy_delay=4':ROOT/'matd3_adam3e4_delay4_U4_T240/v228_actor_layers_replay_fixed.jsonl',
 'MATD3 Adam eps 1e-3':ROOT/'matd3_adam_eps1e3_fixed_T240/v228_actor_layers_replay_fixed.jsonl',
 'MATD3 Adam eps 1e-2':ROOT/'matd3_adam_eps1e2_fixed_T240/v228_actor_layers_replay_fixed.jsonl',
}
read={}
for n,p in cases.items():
 if p.exists():read[n]=[json.loads(x) for x in p.read_text().splitlines() if x]
for fname,title,ylabel,datafun in [
 ('vanilla_hparams_sat99.png','MATD3 saturation on frozen real-replay batch','Fraction of |action|>0.99 (%)',lambda x:x['stats']['sat099']*100),
 ('vanilla_hparams_pretanh.png','MATD3 raw pre-tanh logits on frozen real-replay batch','Mean absolute pre-tanh logits',lambda x:x['stats']['pre_tanh']['mean_abs'])
]:
 fig,ax=plt.subplots(figsize=(10,5.1))
 for name,rows in read.items():
  ax.plot([r['updates'] for r in rows],[datafun(r) for r in rows],label=name,linewidth=1.6,marker='.',markersize=5)
 ax.set(title=title,xlabel='Optimizer updates',ylabel=ylabel)
 ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2);ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8))
 fig.tight_layout();p=FIG/fname;fig.savefig(p,dpi=175);plt.close(fig);print('FIG',p.name,p.stat().st_size)
p=ROOT/'matd3_adam3e4_U4_LAYER_GRAD_T240/V229_ACTOR_FORWARD_BACKWARD_ADAM_CAUSAL.jsonl'
if p.exists():
 records=[json.loads(x) for x in p.read_text().splitlines() if x]
 fig,ax=plt.subplots(figsize=(9.6,5.2))
 ax.plot([r['updates'] for r in records],[r['all_6_agent_mean_abs_grad_a'] for r in records],label='Mean abs dL/da (critic→action)',marker='.')
 ax.plot([r['updates'] for r in records],[r['all_6_agent_mean_abs_grad_z'] for r in records],label='Mean abs dL/dz (through tanh)',marker='.')
 ax.set(yscale='log',xlabel='Optimizer updates',ylabel='Mean |gradient|',title='Actual backward: critic action gradient versus pre-tanh gradient')
 ax.grid(alpha=.25);ax.legend();fig.tight_layout();q=FIG/'actor_gradient_chain_vanishing.png';fig.savefig(q,dpi=175);plt.close(fig);print('FIG',q.name,q.stat().st_size)
 rows={j:[] for j in ('linear_1','linear_2','linear_3')}
 for r in records:
  for j in rows:
   rows[j].append(sum(a['per_linear_counterfactual']['leave_old_'+j]['abs_new_minus_mixed'] for a in r['agents'])/6)
 fig,ax=plt.subplots(figsize=(9.6,5.2))
 for j,ys in rows.items():ax.plot([r['updates'] for r in records],ys,label=j+' keep-old one-step counterfactual',marker='.')
 ax.set(xlabel='Optimizer updates',ylabel='Mean abs difference of logits',title='Single-layer old-weight counterfactual (not additive)')
 ax.legend();ax.grid(alpha=.25);fig.tight_layout();q=FIG/'linear_weight_step_contributions.png';fig.savefig(q,dpi=175);plt.close(fig);print('FIG',q.name,q.stat().st_size)
p=ROOT/'masac_adam3e4_U4_T1000/v229_masac_actor_anatomy.jsonl'
if p.exists():
 records=[json.loads(x) for x in p.read_text().splitlines() if x]
 fig,ax=plt.subplots(figsize=(9.6,5.2))
 ax.plot([r['updates'] for r in records],[r['stats']['mu']['abs_mean'] for r in records],label='MASAC abs(mu) mean',marker='.')
 ax.plot([r['updates'] for r in records],[r['stats']['analytic_stochastic_sat99_probability']*100 for r in records],label='Stochastic action sat probability (%)',marker='.')
 ax.plot([r['updates'] for r in records],[sum(r['stats']['alpha'])/len(r['stats']['alpha']) for r in records],label='Entropy alpha mean',marker='.')
 ax.set(xlabel='Optimizer updates',ylabel='Value (mixed units, see labels)',title='Pure vanilla MASAC actor mu, entropy alpha and Gaussian saturation likelihood')
 ax.grid(alpha=.25);ax.legend();fig.tight_layout();q=FIG/'masac_mu_entropy_saturation.png';fig.savefig(q,dpi=175);plt.close(fig);print('FIG',q.name,q.stat().st_size)
