"""A case seed identifies the same physical trajectory in any batch slot."""
import hashlib

import numpy as np
import pytest
import torch


def make(n, seed=1000000044, device='cpu'):
    from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter
    return WarpOneHopZeroSyncAdapter(n,device=device,seed=seed,horizon=4)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_seed_cases_match_serial_worlds_across_checkpoint_slots_and_sensor_draws(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires Vast CUDA')
    from scripts.eval_pool8100.seeded_worlds_v421 import prepare_independent_seed_bank
    seeds=[1000000044,1000000045,1000000046]
    pool=make(6,device=device)
    reference=make(1,device=device)
    identity=prepare_independent_seed_bank(pool,reference,seeds,repeats=2)
    assert len(identity['case_map_sha256'])==3
    assert len(set(identity['case_map_sha256']))==3
    assert identity['case_seeds']==seeds
    observations=pool.reset(seed=seeds[0])
    cases=[]
    for seed in seeds:
        env=make(1,seed,device)
        cases.append(env)
        expected=env.reset(seed=seed)
        i=seeds.index(seed)
        torch.testing.assert_close(observations[i],expected[0],rtol=0,atol=0)
        torch.testing.assert_close(observations[i+3],expected[0],rtol=0,atol=0)
    for _ in range(4):
        actual=pool.step(torch.zeros(6,6,5,device=device),
                         torch.zeros(6,6,dtype=torch.uint8,device=device),auto_reset=False)
        for i,env in enumerate(cases):
            expected=env.step(torch.zeros(1,6,5,device=device),
                              torch.zeros(1,6,dtype=torch.uint8,device=device),auto_reset=False)
            for slot in (i,i+3):
                for value,ref in zip(actual[:5],expected[:5]):
                    torch.testing.assert_close(value[slot],ref[0],rtol=0,atol=0)
                for field in ('ledger_pos','ledger_neg','ledger_gen','rng','hello_rng'):
                    np.testing.assert_array_equal(pool.world.network.data[field].numpy()[slot],
                                                   env.world.network.data[field].numpy()[0])
    assert pool.world._launch.sensor_calls==4
    with pytest.raises(RuntimeError,match='one.*rollout|prepared'):
        pool.reset(seed=seeds[0])


@pytest.mark.parametrize('seeds',[[1,1],[True,2],[-1,2],[2**31,2]])
def test_seed_bank_rejects_duplicate_or_invalid_case_seeds_before_mutation(seeds):
    from scripts.eval_pool8100.seeded_worlds_v421 import prepare_independent_seed_bank
    pool=make(2);reference=make(1)
    before=pool.world.buffers['truth'].numpy().copy()
    with pytest.raises(ValueError):prepare_independent_seed_bank(pool,reference,seeds)
    np.testing.assert_array_equal(before,pool.world.buffers['truth'].numpy())
