"""Trace the legacy V343 power/observation assertion without changing physics."""
import json
import numpy as np
from tests.test_v343_data_power_frame import make_data_power_world_v343, _step_world

worlds=[make_data_power_world_v343(envs=2,seed=44) for _ in range(2)]
energy=[np.zeros((2,6),np.float64) for _ in worlds]
for _ in range(3):
    for i,(world,power) in enumerate(zip(worlds,[.1,.5])):
        _step_world(world,data_w=power)
        energy[i]+=world.network.data['data_extra_energy_j'].numpy()[:,:6].astype(np.float64)
lo,hi=worlds
a,b=[w.buffers['obs'].numpy() for w in worlds]
changed=np.argwhere(a!=b)
effective=[w.buffers['battery'].numpy().astype(np.float64)-w.buffers['battery_comp'].numpy().astype(np.float64) for w in worlds]
print(json.dumps(dict(shape=a.shape,changed_indices=changed.tolist(),
    changed_values=[[float(a[tuple(ix)]),float(b[tuple(ix)])] for ix in changed],
    battery_difference_j=(effective[0]-effective[1]).tolist(),
    data_energy_difference_j=(energy[1]-energy[0]).tolist()),indent=2))
