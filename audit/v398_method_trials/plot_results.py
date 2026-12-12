"""Publication/export figures from measured JSON; do not fabricate curves."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'docs/v398_method_trials'
LABELS={'baseline':'Baseline','l2_001':'Pre-tanh L2 = 0.001',
        'deadzone_001':'Deadzone weight = 0.01','center':'Center observations',
        'obsnorm':'Observation normalization','returnnorm':'Return scaling',
        'obs_returnnorm':'ObsNorm + return scaling','layernorm':'LayerNorm',
        'silu':'SiLU','elu':'ELU','ln_silu':'LayerNorm + SiLU','small_head':'Small head init',
        'warmup200':'Critic warmup 200','warmup500':'Critic warmup 500',
        'lr1e4':'Actor LR = 1e-4','eps1e4':'Adam epsilon = 1e-4','eps1e3':'Adam epsilon = 1e-3',
        'split':'Separate actor trunks','sop':'SOP output normalization',
        'soft25':'Nested tanh, c = 2.5','soft30':'Nested tanh, c = 3.0',
        'ig':'Inverting gradients','radial':'Radial tanh XY','fix_c':'Proposed Fix C','tier1':'Tier 1 combination'}
FAST_LABELS={'baseline':'Baseline','head_wd01':'Head decay = 0.01',
             'head_row25':'Weight rows <= 2.5',
             'head_bound25':'Weight row norm + |bias| <= 2.5'}


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=160,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight')
    plt.close(fig)


def main():
    rows=json.loads((HERE/'EXPERIMENTS_V398.json').read_text())['experiments']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    cpu=[r for r in rows if not r['online'] and r['device']=='cpu' and r['seed']==44
         and r['critic_updates']==1000 and r['case'].startswith('canonical_')]
    cpu.sort(key=lambda r:r['final_sat99_pct'],reverse=True)
    if cpu:
        fig,axes=plt.subplots(1,2,figsize=(12,11),sharey=True)
        y=np.arange(len(cpu));colors=['#c45145' if r['case']=='canonical_baseline' else
             '#157f78' if r['case'] in ('canonical_sop','canonical_tier1') else '#7488a3' for r in cpu]
        axes[0].barh(y,[r['final_sat99_pct'] for r in cpu],color=colors)
        axes[0].set_yticks(y,[LABELS[r['case'].replace('canonical_','')] for r in cpu]);axes[0].invert_yaxis()
        axes[0].set_xlim(0,105);axes[0].set_xlabel('Action near boundary (%)')
        axes[0].set_title('Final |action| > 0.99')
        for i,r in enumerate(cpu):
            axes[0].text(r['final_sat99_pct']+.8,i,f"{r['final_sat99_pct']:.2f}",va='center',fontsize=8)
        axes[1].barh(y,[r['mapping_J_row_norm_mean'] for r in cpu],color=colors)
        axes[1].set_xlabel('Mean row norm: d(executed action) / d(raw logit)')
        axes[1].set_title('True mapping sensitivity (includes XY / RF)')
        fig.suptitle('V398 CPU: one remedy at a time, same 512 real transitions / seed 44\n1,000 critic updates; warmup cases have fewer actor updates',y=1.01)
        fig.text(.02,-.005,'IG uses a surrogate backward: its displayed sensitivity is the true clamp Jacobian.\nSoft25 cannot exceed 0.99 by construction; zero here does not prove preserved gradients or better return.',fontsize=9)
        fig.tight_layout();save(fig,'V398_CPU_METHOD_COMPARISON')
    long=[r for r in rows if not r['online'] and r['device'].startswith('cuda') and r['critic_updates']>=10000]
    if long:
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for r in long:
            d=json.loads((ROOT/r['source']).read_text());ts=d['trajectory'];x=[t['critic_updates'] for t in ts]
            family=1 if r['case'].startswith('fast_') else 0
            name=r['case'].replace('canonical_','').replace('fast_','')
            label=(FAST_LABELS.get(name,name) if family else LABELS.get(name,name))
            label+=f" (final {r['final_sat99_pct']:.4f}%)"
            axes[0,family].plot(x,[t['sat99_pct'] for t in ts],marker='.',label=label)
            key='raw_abs_max' if family==0 else 'continuous_head_weight_plus_bias_bound'
            v=[t[key] if family==0 else max(t[key]) for t in ts]
            axes[1,family].plot(x,v,marker='.',label=label)
        axes[0,0].set_title('Canonical GPU: sat99');axes[0,1].set_title('Fast GPU: sat99')
        axes[1,0].set_title('Canonical: maximum raw logit')
        axes[1,1].set_title('Fast: maximum (head row norm + absolute bias)')
        axes[1,1].axhline(2.5,color='black',linestyle='--',linewidth=1,label='bias-aware radius 2.5')
        for ax in axes.flat:
            ax.set_xlabel('Critic updates');ax.grid(alpha=.2);ax.legend(fontsize=8)
        for ax in axes[0]:ax.set_ylabel('Percent')
        fig.suptitle('V398 RTX 3060: longer fixed-replay stress test\nMeasured checkpoints only; one seed, strict FP32')
        fig.tight_layout();save(fig,'V398_GPU_STRESS')
    online=[r for r in rows if r['online']]
    if online:
        fig,axes=plt.subplots(1,3,figsize=(15,max(4,len(online)*.5)))
        y=np.arange(len(online));labels=[r['device']+' / '+r['case'].replace('canonical_','C: ').replace('fast_','F: ')
              +(' (same-seed repeat)' if '_REPEAT_' in Path(r['source']).stem else '') for r in online]
        values=[[r['final_sat99_pct'] for r in online],
                [r['run_summary']['last_eval']['eval_return_mean'] for r in online],
                [r['run_summary']['last_eval']['eval_coverage_mean'] for r in online]]
        for j,(ax,vs,title) in enumerate(zip(axes,values,['Training minibatch sat99 (%)','Evaluation mean return','GCS true-target coverage'])):
            ax.barh(y,vs,color='#537b98');ax.set_yticks(y,labels if j==0 else ['']*len(y));ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.15)
        fig.suptitle('Real World online: 1,000 critic updates, seed 44, four evaluation worlds\nCUDA learners use CPU World with explicit transfers; this is not full CUDA World',y=1.03)
        fig.tight_layout();save(fig,'V398_ONLINE_OUTCOMES')
    print(json.dumps({'figures':[p.name for p in OUT.glob('V398_*.png')]}))


if __name__=='__main__':
    main()
