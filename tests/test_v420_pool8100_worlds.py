"""An indexing regression here would silently break paired policy comparisons."""
import importlib
import pytest
import torch


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_repeated_warp_worlds_keep_sensor_and_mac_randomness_identical(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA absent')
    from baselines_clean.unified_e2e_evaluation_v414 import _make_env
    def env(n):
        return _make_env(use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,
            disc_dim=8,horizon=4,device=torch.device(device),seed=1000000044)
    reference=env(2)
    pool=env(6)
    m=importlib.import_module('scripts.eval_pool8100.worlds')
    m.prepare_paired_pool(pool,reference,2)
    obs=reference.reset(seed=1000000044)
    got=pool.reset(seed=1000000044)
    torch.testing.assert_close(got,obs.repeat(3,1,1),atol=0,rtol=0)
    from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
    p1,p2=V419EvalProbe(reference),V419EvalProbe(pool)
    cont=torch.zeros(2,6,5,device=device)
    cont[...,2:]=.07
    disc=torch.full((2,6),7,dtype=torch.uint8,device=device)
    try:
        for _ in range(4):
            a=reference.step(cont,disc,auto_reset=False)
            b=pool.step(cont.repeat(3,1,1),disc.repeat(3,1),auto_reset=False)
            torch.testing.assert_close(b[0],a[0].repeat(3,1,1),atol=0,rtol=0)
            torch.testing.assert_close(b[1],a[1].repeat(3),atol=0,rtol=0)
        rows1,rows2=p1.result()['episode_records'],p2.result()['episode_records']
        for i,r in enumerate(rows2):
            assert {k:v for k,v in r.items() if k!='world_id'}=={
                k:v for k,v in rows1[i%2].items() if k!='world_id'}
    finally:p1.close();p2.close()


def test_padding_worlds_remain_frozen_and_are_excluded_from_active_cohort():
    from baselines_clean.unified_e2e_evaluation_v414 import _make_env,evaluate_vectorized
    from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe
    from scripts.eval_pool8100.worlds import prepare_paired_pool
    from scripts.eval_pool8100.worker import cohort_records
    def env(n):
        return _make_env(use_warp=True,num_envs=n,obs_dim=91,cont_dim=5,
            disc_dim=8,horizon=3,device=torch.device('cpu'),seed=1000000044)
    reference,pool=env(2),env(6)
    prepare_paired_pool(pool,reference,2)
    pool.wp.to_torch(pool.world.buffers['done'])[2:].fill_(1)
    before=pool.wp.to_torch(pool.world.buffers['positions'])[2:].clone()
    class FixedPolicy:
        def act(self,obs,explore=False):
            cont=torch.zeros(len(obs),6,5);cont[...,2:]=.07
            return cont,torch.full((len(obs),6),7,dtype=torch.uint8)
    probe=V419EvalProbe(pool)
    try:
        evaluate_vectorized(FixedPolicy(),pool,horizon=3,seed=1000000044)
        rows=probe.result()['episode_records']
        assert [r['episode_length'] for r in cohort_records(rows,0,2)]==[3,3]
        assert [r['episode_length'] for r in rows[2:]]==[1]*4
        torch.testing.assert_close(pool.wp.to_torch(pool.world.buffers['positions'])[2:],before,atol=0,rtol=0)
    finally:probe.close()
