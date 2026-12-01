import hashlib
from pathlib import Path
import pytest
import torch
from scripts.gpu.v211_observation_preprocess import transform,inverse,MODES
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('mode',MODES)
def test_fixed_transform_invertibility_shape_masks_no_mutation(mode):
    torch.manual_seed(44)
    x=torch.rand(4,6,553,dtype=torch.float32)
    before=x.clone()
    result=transform(x,mode)
    assert result.shape==(4,6,553)
    assert torch.equal(x,before)
    assert torch.allclose(inverse(result,mode),x,atol=1e-7)
    assert torch.equal(result[...,549:553],x[...,549:553])
    assert torch.equal(result[...,514:549],x[...,514:549])
    assert torch.equal(result[...,:14],x[...,:14])


def test_true_initial_map_values_and_affine_hypothesis():
    x=torch.zeros(1,6,553,dtype=torch.float32)
    x[...,214:414]=1.
    x[...,414]=1.
    naive=transform(x,'map_affine')
    ref=transform(x,'reference_center')
    assert float(naive[...,14:514].norm(dim=-1).mean())==pytest.approx(500**.5,rel=1e-6)
    assert float(ref[...,14:514].norm(dim=-1).mean())==pytest.approx(1.,rel=1e-6)
    assert torch.count_nonzero(ref[...,14:414])==0
    assert not torch.equal(naive,ref)


@pytest.mark.parametrize('algorithm',('matd3','masac'))
@pytest.mark.parametrize('mode',MODES)
def test_real_launch_plan_preserves_replay_and_scenario(algorithm,mode,tmp_path):
    cmd,meta=plan_command(algorithm=algorithm,mode=mode,output_dir=tmp_path)
    assert meta['algorithm']==algorithm
    assert meta['observation_transform']==mode
    assert meta['pure_vanilla_algorithm'] is True
    assert meta['seed']==44
    assert [cmd[cmd.index(s)+1] for s in ('--envs','--batch-size','--updates-per-step','--replay-capacity','--steps')]==['1024','2048','4','262144','240']
    assert meta['warmup_transitions']==(131072 if algorithm=='matd3' else 0)
    if algorithm=='matd3':assert cmd[cmd.index('--uniform-warmup-transitions')+1]=='131072'
    assert '--v211-observation-transform' in cmd
    assert '--v210-proposed-pre-tanh-reg' not in cmd


def test_original_scenario_and_actor_code_stay_byte_identical():
    p=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
    code=(ROOT/'scripts/gpu/run_v151_episode_rollout.py').read_text()
    assert 'return obs_pre.transform(encode_actor_input_torch(raw,masks),args.v211_observation_transform)' in code
    assert 'state = old.reshape(args.envs, -1)' in code
    assert 'nextstate = nextobs.reshape(args.envs, -1)' in code
    assert 'obs_pre.bind_learner(learner,args,result)' in code
    assert 'learner.v211_observation_transform=mode' in (ROOT/'scripts/gpu/v211_observation_preprocess.py').read_text()
    assert 'reward_scale' not in code
    adapter=(ROOT/'scripts/gpu/v176_deferred_eval.py').read_text()
    assert "self.v211_observation_transform=metadata.get('v211_observation_transform','raw')" in adapter
    assert 'model_input=transform(obs,self.v211_observation_transform)' in adapter
    assert 'destination=self._event_driven(obs)' in adapter


def test_invalid_mode_fails_closed():
    with pytest.raises(ValueError):transform(torch.zeros(6,553),'adaptive_rms')
    with pytest.raises(ValueError):transform(torch.zeros(6,552),'raw')
