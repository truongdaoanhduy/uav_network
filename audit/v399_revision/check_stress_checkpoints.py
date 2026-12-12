"""Post-run checkpoint verification, preserving original measurement files."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def inspect(root):
    summary=json.loads((root/'SUMMARY.json').read_text())
    report=dict(schema='V399R1_STRESS_CHECKPOINT_CHECK',
        correction='Both mean and max are recomputed from the native checkpoint. This also corrects the legacy run49 mislabeled max field. Original logs, saturation metrics and state hashes are unchanged.',
        checkpoints=[])
    for item in summary['results']:
        p=root/(item['case']+'_native.pt')
        state=torch.load(p,map_location='cpu',weights_only=False)
        counts={'tensor_elements':0,'nonfinite_elements':0}
        def walk(v):
            if isinstance(v,torch.Tensor):
                counts['tensor_elements']+=v.numel()
                if v.is_floating_point():counts['nonfinite_elements']+=int((~torch.isfinite(v)).sum())
            elif isinstance(v,dict):
                for x in v.values():walk(x)
            elif isinstance(v,(list,tuple)):
                for x in v:walk(x)
        walk(state)
        row=dict(case=item['case'],file=p.name,bytes=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),**counts)
        model=state['model_state_dict']
        if item['case'].startswith('fast'):
            w=model['actor.head.weight'];b=model['actor.head.bias'];c=state['config']['cont_dim']
            bounds=w[:c].norm(dim=-1)+b[:c].abs()
            row['max_head_weight_plus_bias']=float(bounds.max())
            row['mean_head_weight_plus_bias']=float(bounds.mean())
            item['final']['mean_head_weight_plus_bias']=row['mean_head_weight_plus_bias']
            item['final']['max_head_weight_plus_bias']=row['max_head_weight_plus_bias']
        report['checkpoints'].append(row)
    for name,data in [('CHECKPOINT_VERIFICATION.json',report),('SUMMARY_CORRECTED.json',summary)]:
        with (root/name).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(report,indent=2))
    assert all(x['nonfinite_elements']==0 for x in report['checkpoints'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);inspect(p.parse_args().root)
