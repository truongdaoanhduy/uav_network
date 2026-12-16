"""A direct learner optimizer resume must keep the same loss coefficient."""
from copy import deepcopy
import pytest
import torch
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32


def agent(coefficient):
    return CanonicalMATD3FP32(num_agents=2,obs_dim=16,cont_dim=5,disc_dim=0,
        hidden_dims=(8,8),pre_tanh_reg=coefficient,device='cpu')


@pytest.mark.parametrize('source,destination',[(.001,0.),(0.,.001)])
def test_direct_optimizer_resume_rejects_changed_loss_without_model_or_clock_mutation(tmp_path,source,destination):
    torch.manual_seed(12);saved=agent(source);path=tmp_path/'learner.pt';saved.save(path)
    torch.manual_seed(99);live=agent(destination)
    for state in live.actor_opt.state.values():state['step'].fill_(7)
    before={k:v.clone() for k,v in live.state_dict().items()}
    clocks={id(p):s['step'].clone() for p,s in live.actor_opt.state.items()}
    with pytest.raises(ValueError,match='pre_tanh_reg'):live.load(path)
    for key,value in before.items():assert torch.equal(live.state_dict()[key],value),key
    for p,state in live.actor_opt.state.items():assert torch.equal(state['step'],clocks[id(p)])


def test_direct_same_loss_resume_and_explicit_weights_transfer_remain_supported(tmp_path):
    source=agent(.001);path=tmp_path/'learner.pt';source.save(path)
    same=agent(.001);same.load(path)
    for key,value in source.state_dict().items():torch.testing.assert_close(same.state_dict()[key],value)
    transfer=agent(0.);before=deepcopy(transfer.actor_opt.state_dict())
    transfer.load(path,load_optimizers=False)
    assert transfer.cfg.pre_tanh_reg==0.
    for key,state in transfer.actor_opt.state_dict()['state'].items():
        for name,value in state.items():torch.testing.assert_close(value,before['state'][key][name])


def test_legacy_checkpoint_without_new_coefficient_is_explicitly_zero(tmp_path):
    source=agent(0.);path=tmp_path/'legacy.pt';source.save(path)
    checkpoint=torch.load(path,weights_only=False)
    checkpoint['config'].pop('pre_tanh_reg');torch.save(checkpoint,path)
    agent(0.).load(path)
    with pytest.raises(ValueError,match='pre_tanh_reg'):agent(.001).load(path)
