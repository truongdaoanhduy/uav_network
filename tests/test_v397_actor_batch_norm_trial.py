"""Real BatchNorm contracts before testing saturation; CPU then explicit CUDA."""
import copy
import os
import pytest
import torch
from audit.v397_followup.actor_batch_norm_trial import ActiveBatchNorm1d, BatchNormMATD3Trial
from baselines_clean.unified_e2e_train_eval_2xt4 import configure_strict_fp32

DEVICE=os.environ.get('V397_TEST_DEVICE','cpu')
PLACEMENT=os.environ.get('V397_BN_PLACEMENT','penultimate')


def make(**kw):
    configure_strict_fp32()
    torch.manual_seed(17)
    return BatchNormMATD3Trial(num_agents=2,obs_dim=16,cont_dim=4,disc_dim=8,
        hidden_dims=(32,32),share_param=True,device=DEVICE,alive_obs_idx=0,
        power_cap_w=.1,p_min_w=.025,p_max_w=.1,policy_delay=2,bn_placement=PLACEMENT,**kw)


def batch():
    torch.manual_seed(5)
    obs=torch.randn(12,2,16,device=DEVICE).clamp(-1,1)
    obs[...,0]=1;obs[...,-8:]=1
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.rand(12,2,4,device=DEVICE)*2-1,
        act_disc=torch.zeros(12,2,dtype=torch.uint8,device=DEVICE),
        reward=torch.randn(12,device=DEVICE),terminated=torch.zeros(12,device=DEVICE),
        valid_mask=torch.ones(12,dtype=torch.bool,device=DEVICE))


def test_masked_bn_mean_variance_and_dead_gradient_match_independent_oracle():
    bn=ActiveBatchNorm1d(2,eps=1e-5,momentum=.1).to(DEVICE)
    x=torch.tensor([[1.,2.],[3.,6.],[1000.,-1000.]],device=DEVICE,requires_grad=True)
    bn.valid_rows=torch.tensor([True,True,False],device=DEVICE)
    y=bn(x)
    expected=torch.tensor([[-1.,-2.],[1.,2.]],device=DEVICE)/torch.sqrt(torch.tensor([1.,4.],device=DEVICE)+1e-5)
    torch.testing.assert_close(y[:2],expected)
    torch.testing.assert_close(y[2],torch.zeros(2,device=DEVICE))
    torch.testing.assert_close(bn.running_mean,torch.tensor([.2,.4],device=DEVICE))
    torch.testing.assert_close(bn.running_var,torch.tensor([1.1,1.7],device=DEVICE))
    y.square().sum().backward()
    assert torch.equal(x.grad[2],torch.zeros(2,device=DEVICE))


def test_target_uses_eval_and_exact_copied_stats_only_after_actor_update():
    a=make();b=batch()
    assert len(a.actor_bns)==(2 if PLACEMENT=='hidden' else 1)
    assert not a.actor.training and not a.target_actor.training
    a.update(b)
    assert int(a.actor_bn.num_batches_tracked)==int(a.target_actor_bn.num_batches_tracked)==0
    a.update(b)
    assert int(a.actor_bn.num_batches_tracked)==int(a.target_actor_bn.num_batches_tracked)==1
    for source,target in zip(a.actor_bns,a.target_actor_bns):
        assert int(source.num_batches_tracked)==1
        for key in ('running_mean','running_var','num_batches_tracked'):
            assert torch.equal(getattr(source,key),getattr(target,key))
    before=copy.deepcopy(a.target_actor.state_dict())
    a.target_actor(b['next_obs'])
    for key,value in a.target_actor.state_dict().items():
        assert torch.equal(value,before[key]),key


@pytest.mark.parametrize('kind',['invalid','dead'])
def test_all_inactive_keeps_parameters_optimizer_and_bn_buffers_after_momentum(kind):
    a=make();b=batch();a.update(b);a.update(b)
    before=copy.deepcopy(a.state_dict())
    opt_before=copy.deepcopy(a.actor_opt.state_dict())
    if kind=='invalid': b['valid_mask'].zero_()
    else: b['obs'][...,0]=0;b['next_obs'][...,0]=0
    a.update(b);a.update(b)
    for key,value in a.state_dict().items():
        assert torch.equal(value,before[key]),key
    def compare(left,right):
        if isinstance(left,torch.Tensor):assert torch.equal(left,right)
        elif isinstance(left,dict):
            assert left.keys()==right.keys()
            for k in left:compare(left[k],right[k])
        elif isinstance(left,(list,tuple)):
            assert len(left)==len(right)
            for x,y in zip(left,right):compare(x,y)
        else:assert left==right
    compare(opt_before,a.actor_opt.state_dict())


def test_eval_action_is_independent_of_other_worlds_and_does_not_update_stats():
    a=make();b=batch();a.update(b);a.update(b)
    # Even a caller's train() must not turn action collection into BN training.
    a.train()
    before=copy.deepcopy(a.actor.state_dict())
    one=a.act(b['obs'][:1],explore=False)
    other=b['obs'][1:].clone()*100
    many=a.act(torch.cat((b['obs'][:1],other)),explore=False)
    torch.testing.assert_close(one[0],many[0][:1],atol=2e-6,rtol=2e-5)
    assert torch.equal(one[1],many[1][:1])
    for key,value in a.actor.state_dict().items():
        assert torch.equal(value,before[key]),key


def test_single_active_row_uses_running_statistics_without_updating_them():
    bn=ActiveBatchNorm1d(2).to(DEVICE)
    bn.valid_rows=torch.tensor([True,False],device=DEVICE)
    x=torch.tensor([[2.,4.],[1000.,-1000.]],device=DEVICE)
    old=copy.deepcopy(bn.state_dict());y=bn(x)
    torch.testing.assert_close(y[0],x[0]/(1+bn.eps)**.5)
    assert torch.equal(y[1],torch.zeros(2,device=DEVICE))
    for key,value in bn.state_dict().items():assert torch.equal(value,old[key]),key


def test_bn_affine_parameters_are_optimized_and_target_is_not_trainable():
    a=make();b=batch();old=a.actor_bn.weight.detach().clone()
    a.update(b);a.update(b)
    assert not torch.equal(old,a.actor_bn.weight)
    assert all(not p.requires_grad for p in a.target_actor.parameters())
    assert all(p.dtype==torch.float32 for p in a.parameters())


def test_trial_rejects_unsupported_architecture_and_checkpoint(tmp_path):
    with pytest.raises(ValueError,match='shared actor'):
        make(share_actor=False)
    with pytest.raises(ValueError,match='feature norm'):
        make(actor_feature_norm=True)
    with pytest.raises(RuntimeError,match='audit-only'):
        make().save(tmp_path/'bad.pt')
