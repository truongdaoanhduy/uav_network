"""Count actual Warp `.numpy()` calls per active one-hop CPU step.

Not a GPU synchronization benchmark: CUDA requires hardware. Call-site counts
are a reproducible CPU upper-bound warning of potential GPU readbacks.
"""
from __future__ import annotations
import collections,inspect,json,traceback
import torch,warp as wp
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

counts=collections.Counter()
original=wp.array.numpy

def counted(self,*args,**kwargs):
    frame=traceback.extract_stack(limit=3)[-2]
    counts[(frame.filename.rsplit('/',1)[-1],frame.lineno)]+=1
    return original(self,*args,**kwargs)

wp.array.numpy=counted
try:
    torch.set_num_threads(1)
    result=run_one_hop_cpu_v365(envs=2,steps=2,batch_size=3,updates_per_step=0,
        replay_capacity=8,hello_frame_bytes=82,neighbor82_v377=True)
finally:
    wp.array.numpy=original
print(json.dumps({'total_numpy_calls':sum(counts.values()),'vector_steps':2,
    'numpy_calls_per_step':sum(counts.values())/2,
    'top_call_sites':[{'file':name,'line':line,'count':count}
       for (name,line),count in counts.most_common(30)],
    'world_device':result['world_device'],'trained':result['training_updates']},indent=2))
