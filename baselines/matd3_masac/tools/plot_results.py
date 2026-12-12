"""Plot saved seed44 study results, never train or mutate source evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
data=json.loads((root/'evidence/SUMMARY.json').read_text())
out=root/'figures';out.mkdir(exist_ok=True)
offline=[r for r in data['rows'] if r['phase']=='offline']
online=[r for r in data['rows'] if r['phase']=='online']
x=np.arange(9);width=.38
fig,axes=plt.subplots(2,2,figsize=(14,9.5))
for ax,rows,title in ((axes[0,0],offline,'A. Fixed replay: final output saturation'),
                      (axes[0,1],online,'B. CPU World: final evaluation output saturation')):
    ax.bar(x-width/2,[r['sat99'] for r in rows],width,color='#386585',label='sat99: |tanh(z)| > .99')
    ax.bar(x+width/2,[r['exact_zero'] for r in rows],width,color='#BD633E',label='Exactly zero local tanh derivative')
    ax.set(title=title,ylabel='Continuous components (%)',ylim=(0,116))
    ax.legend(fontsize=8,loc='upper right')
    for i,r in enumerate(rows):
        ax.text(i-width/2,r['sat99']+2,f"{r['sat99']:.2f}",ha='center',fontsize=8)
for ax,key,title,color,scale in ((axes[1,0],'mean_return','C. CPU World: raw task return','#386585',1),
                                (axes[1,1],'coverage','D. CPU World: GCS target coverage','#247968',100)):
    values=[r[key]*scale for r in online]
    ax.bar(x,values,.65,color=color)
    for i,value in enumerate(values):
        ax.annotate(f'{value:,.1f}',(i,value),xytext=(0,-12 if value<0 else 3),
                    textcoords='offset points',ha='center',fontsize=8)
    ax.set(title=title,ylabel='Mean raw return (higher is better)' if key=='mean_return' else 'Coverage (%)')
    if key=='mean_return':ax.set_ylim(min(values)*1.15,0)
    else:ax.set_ylim(0,max(50,max(values)*1.2))
for ax in axes.flat:
    ax.set_xticks(x,[f'A{i}' for i in range(9)])
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.suptitle('MATD3 activation / observation normalization — CPU, one seed (44)',fontsize=15)
fig.text(.5,.055,'A0: Tanh/Tanh   A1: ReLU/Tanh   A2: ReLU/ReLU   A3–A5: A0–A2 + input norm',ha='center',fontsize=10)
fig.text(.5,.032,'A6: A5 + actor LayerNorm   A7: A5 + reward scale .01   A8: A7 + soft raw-logit L2 .05',ha='center',fontsize=10)
fig.text(.5,.009,'Replay: 1,000 critic updates. World: 512 vector steps, 4 envs, 448 critic updates; 128-step evaluation. No convergence claim.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.085,1,.96))
fig.savefig(out/'ACTIVATION_OBSNORM_RESULTS.png',dpi=180)
fig.savefig(out/'ACTIVATION_OBSNORM_RESULTS.pdf')
plt.close(fig)

z=np.linspace(-5,5,1201);t=np.tanh(z)
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
axes[0].plot(z,t,label='tanh(z)',color='#386585',lw=2)
axes[0].plot(z,np.maximum(z,0),label='ReLU(z)',color='#BD633E',lw=2)
axes[0].set(title='Activation values',xlabel='Preactivation z',ylabel='Output')
axes[1].plot(z,1-t*t,label="tanh derivative = 1 - tanh²(z)",color='#386585',lw=2)
axes[1].plot(z,(z>0).astype(float),label='ReLU derivative = 0 or 1 (away from 0)',color='#BD633E',lw=2)
axes[1].set(title='Local derivatives: tanh peaks at 1 near zero',xlabel='Preactivation z',ylabel='Local derivative',ylim=(-.05,1.1))
for ax in axes:
    ax.axvline(0,color='grey',lw=.6);ax.grid(alpha=.15);ax.legend(fontsize=8)
    ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig(out/'TANH_RELU_DERIVATIVES.png',dpi=180)
fig.savefig(out/'TANH_RELU_DERIVATIVES.pdf')
print('Rendered both recorded-result and analytic-derivative figures.')
