import pytest
import torch
from uav_network.algorithms.core.optimization import scalar_metrics

@pytest.mark.parametrize('batch',['0','1'])
def test_scalar_metrics_empty_and_mixed_int64_preserve_exact_counts(monkeypatch,batch):
    monkeypatch.setenv('UAV_BATCH_SCALAR_METRICS',batch)
    assert scalar_metrics({})=={}
    count=2**60+1
    m=scalar_metrics({'count':torch.tensor(count,dtype=torch.int64),'loss':torch.tensor(.5)})
    assert type(m['count']) is int
    assert m['count']==count
    assert m['loss']==.5
