"""Read-only byte comparison of saved session state and initialized replay rows."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import torch


def identical(x,y,path):
    assert type(x) is type(y),(path,type(x),type(y))
    if isinstance(x,torch.Tensor):
        assert x.dtype==y.dtype and x.shape==y.shape,path
        assert x.detach().cpu().contiguous().numpy().tobytes()==y.detach().cpu().contiguous().numpy().tobytes(),path
    elif isinstance(x,np.ndarray):
        assert x.dtype==y.dtype and x.shape==y.shape,path
        assert x.tobytes()==y.tobytes(),path
    elif isinstance(x,dict):
        assert x.keys()==y.keys(),path
        for k in x:identical(x[k],y[k],path+'.'+str(k))
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y),path
        for i,(a,b) in enumerate(zip(x,y)):identical(a,b,path+f'[{i}]')
    elif isinstance(x,float):assert struct.pack('!d',x)==struct.pack('!d',y),path
    else:assert x==y,path


def run(left,right,report):
    a=torch.load(left,map_location='cpu',weights_only=False)
    b=torch.load(right,map_location='cpu',weights_only=False)
    fields=['agent_state','obs','env_state','rng_states','step','total_updates',
            'last_eval','best_eval_return']
    for field in fields:identical(a[field],b[field],field)
    ra,rb=a['replay_state'],b['replay_state']
    for k in ('schema','dims','t_ptr','total_steps'):identical(ra[k],rb[k],'replay.'+k)
    ta,tb=ra['tensors'],rb['tensors'];assert ta.keys()==tb.keys()
    E,T,_,_,_,_,F,_,_=ra['dims'];M=min(ra['total_steps'],T)
    B=int(ta['_boundary_ptr']);identical(ta['_boundary_ptr'],tb['_boundary_ptr'],'boundary_ptr')
    primary={'obs','act_cont','act_disc','reward','terminated','truncated','boundary_id','privileged'}
    boundary={'boundary_next_obs','boundary_next_priv'}
    compared={}
    for key in ta:
        if key in primary:
            x,y=ta[key][:M],tb[key][:M];scope=f'primary rows 0:{M}'
        elif key in boundary:
            x,y=ta[key][:min(B,F)],tb[key][:min(B,F)];scope=f'written boundary rows 0:{min(B,F)}; sink rows excluded'
        else:
            x,y=ta[key],tb[key];scope='entire tensor'
        identical(x,y,'replay.'+key);compared[key]=scope
    result=dict(schema='V399R1_RESUME_STATE_BYTE_VERIFICATION',status='PASS',
        session_fields=fields,replay_metadata=['schema','dims','t_ptr','total_steps'],
        replay_tensors=compared,primary_rows_written=M,boundary_entries_written=B,
        excluded='Only unwritten primary/boundary payload and nonsemantic boundary sink rows. No replay sampling or training executed.',
        checkpoints=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (left,right)])
    with report.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('left',type=Path);p.add_argument('right',type=Path);p.add_argument('report',type=Path)
    args=p.parse_args();run(args.left,args.right,args.report)
