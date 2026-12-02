#!/usr/bin/env python3
"""Real FP32 GPU trial evidence figures, no invented points."""
import pathlib,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path('/workspace/v228_tanh_gpu_trials')
jobs={'Raw / Adam':'raw_E256_R65536_T240',
      'DS reference center':'reference_center_E256_R65536_T240',
      'SOP output normalization':'sop_td3_plus_E256_R65536_T240',
      'Ackermann pre-tanh L2':'preg_ackermann_E256_R65536_T240',
      'Actor SGD':'actor_sgd_E256_R65536_T240'}
read={}
for label,folder in jobs.items():
 p=R/folder/'v228_actor_layers_replay_fixed.jsonl'
 if p.is_file():
  read[label]=[json.loads(q) for q in p.read_text().splitlines() if q]
figdir=R/'figures';figdir.mkdir(exist_ok=True)
cases=[
 ('saturation_by_actor_update.png','Fraction of actual action coordinates at |a|>0.99 (%)',
  'Tanh saturation on a fixed replay minibatch',
  lambda x:x['stats']['sat099']*100,False),
 ('pretanh_logit_by_actor_update.png','Mean |actor pre-tanh z|',
  'Raw pre-tanh activations; SOP effective logits normalized at action output',
  lambda x:x['stats']['pre_tanh']['mean_abs'],False),
 ('actor_grad_norm_by_actor_update.png','Max L2 actor parameter gradient over six agents',
  'Actor gradient through optimization; 5 controlled methods',
  lambda x:max(x['stats']['actor_grads_l2']),True),
]
for filename,ylabel,title,val,log_y in cases:
 fig,ax=plt.subplots(figsize=(9.0,4.75))
 for name,rows in read.items():
  x=[r['updates'] for r in rows if r['updates']>=2]
  y=[val(r) for r in rows if r['updates']>=2]
  ax.plot(x,y,marker='o',markersize=3,label=name)
 ax.set(title=title,xlabel='Optimizer updates',ylabel=ylabel)
 if log_y:ax.set_yscale('log')
 ax.grid(True,alpha=0.3)
 ax.legend(loc='best',fontsize=8)
 fig.tight_layout()
 path=figdir/filename
 fig.savefig(path,dpi=170)
 plt.close(fig)
 print('FIGURE',path,str(path.stat().st_size)+' bytes')
