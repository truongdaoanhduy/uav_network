"""V210 proposed loss is opt-in and cannot contaminate original V208/V209 baseline."""
from pathlib import Path
import hashlib,pytest,torch
from scripts.gpu.v210_proposed_preg_probe import CASES,plan_command
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('name',list(CASES))
def test_plan_labels_nonbaseline_and_flags(name,tmp_path):
 cmd,cfg=plan_command(name=name,output_dir=tmp_path)
 assert cfg['critic_lr']==3e-4
 assert cfg['modified_algorithm']==(cfg['proposed_pre_tanh_reg']>0)
 assert cfg['noncanonical_initialization']==cfg['proposed_final_init']
 assert ('--v210-proposed-pre-tanh-reg' in cmd)==cfg['modified_algorithm']
 assert ('--v210-proposed-actor-final-init' in cmd)==cfg['proposed_final_init']
 assert '--independent-bmm' in cmd
 assert '--share-actor-parameters' not in cmd


def test_original_frozen_actor_sha_and_proposal_is_separate():
 path=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 s=(ROOT/'scripts/gpu/v199_independent_bmm.py').read_text()
 assert "getattr(self,'v210_proposed_pre_tanh_reg',0.0)" in s
 assert 'reg_per_actor=raw_logits.square().mean(dim=(1,2))' in s
 assert 'per_actor=per_actor+lam*reg_per_actor' in s


def test_preg_has_nonzero_gradient_at_exact_saturated_tanh():
 z=torch.tensor([10.0],dtype=torch.float32,requires_grad=True)
 # A vanilla saturated actor has zero derivative through tanh, but a
 # truly separate raw-logit penalty can move even a fully saturated logit.
 vanilla=torch.tanh(z).sum();vanilla.backward(retain_graph=True)
 assert float(z.grad)==0.0
 z.grad=None
 loss=vanilla+0.001*z.square().mean()
 loss.backward()
 assert abs(float(z.grad)-0.02)<1e-6


def test_cli_requires_explicit_proposed_method_guard():
 s=(ROOT/'scripts/gpu/v155_cli/v151.py').read_text()
 assert 'args.v210_proposed_pre_tanh_reg or args.v210_proposed_actor_final_init' in s
 assert 'not args.independent_bmm' in s
 assert 'args.resume is not None' in s
