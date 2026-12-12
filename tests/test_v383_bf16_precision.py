import torch
from uav_network.algorithms.core.precision import MixedPrecision,validate_precision_state
from uav_network.algorithms.configuration.schema import LearnerConfig

def test_advertised_bf16_executes_cpu_forward_and_unscaled_optimizer_and_resume():
    c=LearnerConfig();c.runtime.amp_mode='bf16';c.validate()
    p=MixedPrecision('bf16','cpu',('critic',))
    model=torch.nn.Linear(3,1);opt=torch.optim.Adam(model.parameters(),lr=.01)
    with p.autocast():
        output=model(torch.ones(4,3))
        assert output.dtype==torch.bfloat16
        loss=output.float().square().mean()
    norm=p.step('critic',loss,opt,model.parameters(),1.)
    assert torch.isfinite(norm)
    assert all(v.dtype==torch.float32 for v in model.parameters())
    state=p.state_dict();validate_precision_state(state,'bf16',('critic',))
    assert state['scalers']=={}
    assert state['counts']['critic']=={'attempted':1,'applied':1,'skipped':0}
    restored=MixedPrecision('bf16','cpu',('critic',));restored.load_state_dict(state)
    assert restored.state_dict()==state
    assert restored.metrics()['amp/critic/scale']==1.
