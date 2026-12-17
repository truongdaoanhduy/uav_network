"""Host-staged canonical seed banks preserve trajectories without a live GPU reference."""
import copy
import os
from pathlib import Path

import numpy as np
import pytest
import torch


def make(n,device='cpu'):
    from baselines_clean.runtime_guards_v421 import make_env_v421
    return make_env_v421(use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,disc_dim=8,horizon=4,
        device=torch.device(device),seed=1000000044,reward_mode='auto',strict_host_checks=False)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_host_snapshot_repeats_all_seed_rng_and_episode_data_exactly(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires CUDA')
    from scripts.eval_pool8100.seeded_worlds_v421 import prepare_independent_seed_bank
    from scripts.eval_pool8100.bank_transfer_v421 import capture_bank_snapshot,restore_bank_snapshot
    bank=make(2,device);reference=make(1,device);pool=make(6,device)
    identity=prepare_independent_seed_bank(bank,reference,[1000000044,1000000045])
    snapshot=capture_bank_snapshot(bank,identity=identity)
    restored=restore_bank_snapshot(pool,snapshot)
    assert restored['case_seeds']==identity['case_seeds']
    expected=bank.reset(seed=1000000044);actual=pool.reset(seed=1000000044)
    torch.testing.assert_close(actual,expected.repeat(3,1,1),atol=0,rtol=0)
    for _ in range(4):
        a=bank.step(torch.zeros(2,6,5,device=device),torch.zeros(2,6,dtype=torch.uint8,device=device),auto_reset=False)
        b=pool.step(torch.zeros(6,6,5,device=device),torch.zeros(6,6,dtype=torch.uint8,device=device),auto_reset=False)
        for x,y in zip(b[:5],a[:5]):
            torch.testing.assert_close(x,y.repeat(3,*([1]*(y.ndim-1))),atol=0,rtol=0)
        for key in ('ledger_pos','ledger_neg','ledger_gen','rng','hello_rng'):
            np.testing.assert_array_equal(pool.world.network.data[key].numpy(),
                np.tile(bank.world.network.data[key].numpy(),(3,*([1]*(bank.world.network.data[key].ndim-1)))))
    with pytest.raises(RuntimeError,match='one.*rollout|prepared'):pool.reset(seed=1000000044)


@pytest.mark.parametrize('corruption',['shape','dtype','duplicate_seed'])
def test_invalid_snapshot_fails_before_reset_or_any_array_copy(corruption):
    from scripts.eval_pool8100.seeded_worlds_v421 import prepare_independent_seed_bank
    from scripts.eval_pool8100.bank_transfer_v421 import capture_bank_snapshot,restore_bank_snapshot
    bank=make(2);ref=make(1);pool=make(4)
    identity=prepare_independent_seed_bank(bank,ref,[1000000044,1000000045])
    snapshot=capture_bank_snapshot(bank,identity=identity)
    if corruption=='shape':snapshot['array_payloads']['buffers/truth']=snapshot['array_payloads']['buffers/truth'][:,:-1]
    elif corruption=='dtype':snapshot['array_payloads']['buffers/truth']=snapshot['array_payloads']['buffers/truth'].float()
    else:snapshot['identity']['case_seeds'][1]=snapshot['identity']['case_seeds'][0]
    before=pool.world.buffers['truth'].numpy().copy()
    with pytest.raises(ValueError):restore_bank_snapshot(pool,snapshot)
    np.testing.assert_array_equal(before,pool.world.buffers['truth'].numpy())


def test_case_bank_subprocess_exits_and_reuses_only_checksum_verified_payload(tmp_path):
    from scripts.eval_pool8100.case_bank_v421 import obtain_case_snapshot
    from scripts.eval_pool8100.coordinator import evaluation_source_digest
    from scripts.eval_pool8100.seed_metadata_v421 import PROTOCOL
    args=dict(directory=tmp_path,seed=1000000044,size=2,protocol=PROTOCOL,
        device='cpu',horizon=4,evaluator_digest=evaluation_source_digest())
    snapshot=obtain_case_snapshot(**args)
    assert snapshot['builder_pid']!=os.getpid()
    assert not Path('/proc',str(snapshot['builder_pid'])).exists()
    assert snapshot['identity']['case_seeds']==[1000000044,1000000045]
    path=next(tmp_path.glob('*.pt'));stamp=path.stat().st_mtime_ns
    assert obtain_case_snapshot(**args)['builder_pid']==snapshot['builder_pid']
    assert path.stat().st_mtime_ns==stamp
    with path.open('ab') as stream:stream.write(b'corruption')
    with pytest.raises(ValueError,match='SHA|checksum'):obtain_case_snapshot(**args)
