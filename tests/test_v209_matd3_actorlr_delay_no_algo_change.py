"""V209 optimizer hyperparameter ablation keeps frozen original MATD3 algorithm intact."""
from pathlib import Path
import hashlib,pytest
from scripts.gpu.v209_vanilla_lr_delay_probe import CASES,plan_command
from scripts.gpu.v208_run_job import check_source
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('name,lr,delay',[(n,*params) for n,params in CASES.items()])
@pytest.mark.parametrize('variant',['independent','shared'])
def test_v209_real_parser_command_pairing(name,lr,delay,variant,tmp_path):
 command,meta=plan_command(name=name,output_dir=tmp_path,variant=variant)
 assert meta['seed']==44 and meta['fp32']
 assert (meta['envs'],meta['batch_size'],meta['updates_per_step'])==(1024,2048,4)
 assert meta['critic_lr']==0.0003
 assert meta['actor_lr']==(0.0003 if lr is None else lr)
 assert meta['policy_delay']==(2 if delay is None else delay)
 assert ('--v209-matd3-actor-lr' in command)==(lr is not None)
 assert ('--v209-matd3-policy-delay' in command)==(delay is not None)
 assert ('--share-actor-parameters' in command)==(variant=='shared')
 assert ('--independent-bmm' in command)==(variant=='independent')
 assert '--steps' in command and command[command.index('--steps')+1]=='240'
 assert '--v207-actor-batchnorm' not in command
 assert '--v210-pre-tanh-reg' not in command


def test_v209_paired_val100_seed_and_no_test1000_leakage():
 p=(ROOT/'scripts/gpu/v209_paired_val100_one.py').read_text()
 assert "if args.seed!=144044:" in p
 assert 'evaluate_one(args.checkpoint,args.algorithm,seed=args.seed,episodes=100)' in p
 assert 'test_episodes' not in p


def test_actor_only_lr_never_changes_canonical_matd3():
 assert check_source()
 p=ROOT/'uav_network/algorithms/baselines/canonical_continuous.py'
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
 worker=(ROOT/'scripts/gpu/run_v151_episode_rollout.py').read_text()
 override=(ROOT/'scripts/gpu/v209_hparam_override.py').read_text()
 assert 'hp_overrides.apply_config(cfg,args,configure_learner(cfg,args),result)' in worker
 assert 'hp_overrides.apply_learner(learner,args,hp,result)' in worker
 assert 'for opt in learner.actor_opts:' in override
 assert 'result["v209_critic_lr_effective"]==[float(hp.learning_rate)]' in override
 assert 'cfg.matd3.policy_delay=int(args.v209_matd3_policy_delay)' in override
 assert 'pre_tanh_reg' not in worker


def test_v209_cli_opt_in_fail_closed():
 s=(ROOT/'scripts/gpu/v155_cli/v151.py').read_text()
 assert 'args.algorithm != "matd3"' in s
 assert 'args.resume is not None' in s
 assert 'args.lr_schedule != "constant"' in s
 assert 'not args.fast_t4_profile' in s
 assert 'not args.v200_flex_baseline' in s
 assert 'type=float,choices=(0.0003,0.0001,0.00005)' in s
 assert 'type=int,choices=(2,4)' in s
