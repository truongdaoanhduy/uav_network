"""Controlled CUDA event-state comparison; no change to resident V421 learner."""
from pathlib import Path
import json
import numpy as np
from tests.test_v422_no_route_backoff import case
from baselines_clean.no_route_network_v422 import attach_network_v422
from zhang_xue.gpu.state_v67 import NEVER_US
rows=[]
for busy,routable in [(False,False),(True,False),(True,True),(False,True)]:
    a=case(busy=busy,routable=routable,device='cuda:0')
    b=case(busy=busy,routable=routable,device='cuda:0')
    hook=attach_network_v422(b)
    a.step(duration_us=1);b.step(duration_us=1)
    differences=[k for k in a.data if not np.array_equal(a.data[k].numpy(),b.data[k].numpy())]
    if busy or routable:assert differences==[],differences
    else:
        assert int(a.data['source_listen_poll_due'].numpy()[0,a.dims.n_radio])==1000020
        assert int(b.data['source_listen_poll_due'].numpy()[0,b.dims.n_radio])==NEVER_US
    assert int(b.data['overflow'].numpy()[0])==0
    rows.append(dict(busy=busy,routable=routable,different_arrays=differences,overflow=0))
    hook.close()
p=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/v422_cuda_mac_result.json')
p.write_text(json.dumps(dict(status='PASS',device='cuda:0',cases=rows),indent=2)+'\n')
print(p.read_text())
