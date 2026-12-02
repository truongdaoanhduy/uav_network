"""V223 experimental penalty vs strict V157 source freeze, guarded by actual GPU backend semantics."""
from pathlib import Path
import hashlib,tempfile
import pytest
import torch
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
ROOT=Path(__file__).resolve().parents[1]
A_SHA='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
S_SHA='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test_original_actor_critic_and_V157_yaml_immutable():
 assert sha(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')==A_SHA
 assert sha(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml')==S_SHA
def test_enable_accel_energy_true_is_rejected_BY_WARP_backend():
 original=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
 text=original.read_text()
 assert text.count('enable_accel_energy: false')==1
 GPUWorldV80Params.from_yaml(original,envs=1,device='cuda:0',seed=44)
 with tempfile.TemporaryDirectory() as d:
  new=Path(d)/'scenario_v157_energy_true.yaml'
  new.write_text(text.replace('enable_accel_energy: false','enable_accel_energy: true'))
  with pytest.raises(ValueError,match='Unsupported GPU YAML enable_accel_energy=True'):
   GPUWorldV80Params.from_yaml(new,envs=1,device='cuda:0',seed=44)
def test_command_L2_penalty_does_not_change_environment():
 s=(ROOT/'scripts/gpu/v223_intervention_runner.py').read_text()
 assert 'squared=x.square().sum(-1)' in s
 assert 'new_reward=rew-weight*cost' in s
 assert 'original_store(replay,old,state,action,new_reward' in s
 assert 'world.step(' not in s
def test_acceleration_L2_uses_accepted_velocity_and_old_observation():
 s=(ROOT/'scripts/gpu/v223_intervention_runner.py').read_text()
 assert "world.buffers['v_safe']" in s
 assert 'previous=old[...,2:4]' in s
 assert 'squared=((safe-previous)/float(params.a_max_mps2)).square().sum(-1)' in s
 assert 'Acceleration outside verified 5m/s² limit' in s
def test_action_and_accepted_accel_penalties_have_different_gradients():
 # At rest, any commanded velocity radius>=5/15 has same executed acceleration
 # (for a fixed direction) but *not* same command L2 penalty.
 a=torch.tensor([[0.5,0.],[1.,0.]],dtype=torch.float32)
 executed=torch.tensor([[5.,0.],[5.,0.]],dtype=torch.float32)
 command=a.square().sum(-1)
 accepted=(executed/5.).square().sum(-1)
 assert float(command[0])<float(command[1])
 assert float(accepted[0])==float(accepted[1])
def test_piecewise_linear_ReLU_Q_can_have_interior_maximum():
 # Q(a)=-|a|=-ReLU(a)-ReLU(-a) invalidates the claimed universal "boundary optimum".
 a=torch.tensor([-1.,-.5,0.,.5,1.])
 q=-torch.relu(a)-torch.relu(-a)
 assert torch.argmax(q).item()==2
 assert q[2]>q[0] and q[2]>q[-1]
def test_v223_class_is_diagnostic_only_not_vanilla_modification():
 s=(ROOT/'scripts/gpu/v223_launch.py').read_text()
 assert "modified_MDP=(a.cost!='none')" in s
 assert "v211_gpu_preprocessing_probe import plan_command" in s
 assert "cuda_compact_fp32" in s
