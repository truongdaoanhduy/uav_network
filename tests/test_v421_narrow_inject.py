"""Narrow descriptors must preserve every network-state byte, including dense packets."""
import numpy as np
import pytest
import torch
import warp as wp


def make(device):
    from baselines_clean.runtime_guards_v421 import make_env_v421
    return make_env_v421(use_warp=True,num_envs=2,obs_dim=91,cont_dim=5,disc_dim=8,horizon=8,
        device=torch.device(device),seed=44,reward_mode='auto',strict_host_checks=False)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('case',['sparse','dense','queue_full','failed_and_silent','benchmark_reject'])
def test_narrow_injection_matches_all_original_network_buffers_byte_for_byte(device,case):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires CUDA')
    from scripts.eval_pool4000.narrow_inject_v421 import make_inject_view,inject_unfailed_v421
    from zhang_xue.gpu.kernels.inject_v67 import inject_v67_unfailed
    a,b=make(device),make(device);x,y=a.world.network,b.world.network
    data=x.data
    for field in ('pending_valid','pdr_invalid','overflow'):wp.to_torch(data[field]).zero_()
    wp.to_torch(data['now']).fill_(100000000)
    wp.to_torch(data['ledger_gen']).fill_(-1)
    wp.to_torch(data['ledger_pos']).fill_(256)
    wp.to_torch(data['ledger_neg']).zero_()
    wp.to_torch(data['ack_origin_gen']).fill_(-1)
    count=5 if case=='sparse' else 400
    generations=torch.arange(1,count+1,dtype=torch.int16,device=device)
    wp.to_torch(data['ledger_gen'])[...,:count].copy_(generations)
    dest=wp.full((2,6),6,dtype=wp.int32,device=device)
    failed=wp.zeros(2,dtype=wp.uint8,device=device)
    if case=='queue_full':
        wp.to_torch(data['q_used']).fill_(1);wp.to_torch(data['q_count']).fill_(200)
        wp.to_torch(data['q_expiry']).fill_(200000000)
        wp.to_torch(data['q_order']).copy_(torch.arange(200,dtype=torch.uint8,device=device))
    elif case=='failed_and_silent':
        wp.to_torch(failed)[0]=1;wp.to_torch(dest)[1,0]=-1
        wp.to_torch(data['radio_alive'])[1,3]=0
    elif case=='benchmark_reject':wp.to_torch(data['source_bench_enabled'])[0]=1
    before_pid=data['next_pid'].numpy().copy()
    for key,value in data.items():wp.copy(y.data[key],value)
    view=make_inject_view(y.state)
    for key in view._cls.vars:assert getattr(view,key).ptr==getattr(y.state,key).ptr
    wp.launch(inject_v67_unfailed,(2,6),[x.state,x.dims,dest,failed],device=device)
    wp.launch(inject_unfailed_v421,(2,6),[view,y.dims,dest,failed],device=device)
    assert (data['next_pid'].numpy()>before_pid).any(), 'The oracle did not exercise packet creation'
    if case in ('sparse','dense'):
        assert int(data['pending_entries'].numpy().max())==(30 if case=='sparse' else 62)
    for key,value in data.items():
        assert value.numpy().tobytes()==y.data[key].numpy().tobytes(),key


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_narrow_launcher_preserves_rollout_observations_rewards_and_rng(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires CUDA')
    from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
    a,b=make(device),make(device)
    b.world._launch=NarrowInjectLaunchV421(b.world._launch)
    x,y=a.reset(seed=44),b.reset(seed=44)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    action=torch.zeros(2,6,5,device=device);action[...,2:]=.07
    dest=torch.full((2,6),7,dtype=torch.uint8,device=device)
    for _ in range(6):
        x=a.step(action,dest,auto_reset=False);y=b.step(action,dest,auto_reset=False)
        for p,q in zip(x[:5],y[:5]):torch.testing.assert_close(p,q,atol=0,rtol=0)
    for key,value in a.world.network.data.items():
        assert value.numpy().tobytes()==b.world.network.data[key].numpy().tobytes(),key


def test_narrow_algorithm_ast_only_changes_names_and_state_annotation():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    kernels=root/'research/zhang_xue/src/zhang_xue/gpu/kernels'
    originals={n.name:n for path in (kernels/'inject_v67.py',kernels/'inject_payload_v388.py')
        for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef)}
    revised={n.name:n for n in ast.walk(ast.parse(
        (root/'scripts/eval_pool4000/narrow_inject_v421.py').read_text()))
        if isinstance(n,ast.FunctionDef)}
    pairs={'_inflight_covers_v305':'_inflight_covers_v305_v421',
        '_pack_pending_entry_v276':'_pack_pending_entry_v276_v421',
        '_pack_mule_tier_topk_v384':'_pack_mule_tier_topk_v384_v421',
        '_inject_v67_lane':'_inject_v67_lane_v421',
        'inject_v67':'inject_v421','inject_v67_unfailed':'inject_unfailed_v421'}
    names={**pairs,'NetworkBuffersV67':'NetworkInjectViewV421'}
    class Rename(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id in names:node.id=names[node.id]
            return node
        def visit_FunctionDef(self,node):
            if node.name in names:node.name=names[node.name]
            return self.generic_visit(node)
    for before,after in pairs.items():
        expected=Rename().visit(originals[before])
        assert ast.dump(expected,include_attributes=False)==ast.dump(
            revised[after],include_attributes=False),before
