"""P02.1 operational risk regressions; frozen scenario/algorithms must not change."""
from pathlib import Path
import importlib.util
import inspect
import subprocess
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
def _module(path):
 spec=importlib.util.spec_from_file_location(path.stem,path)
 module=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(module)
 return module

def test_replay_restore_copies_cpu_state_into_gpu_without_duplicate_staging():
 m=_module(ROOT/'scripts/gpu/p02_run_state.py')
 source=inspect.getsource(m.restore_replay)
 assert 'copy_(record["fields"][name])' in source
 assert '.to(dst.device)' not in source

def test_resume_json_uses_target_steps_and_truthful_operational_mode():
 s=(ROOT/'scripts/gpu/run_v81_real_rollout.py').read_text()
 assert 'result["steps"] = args.steps' in s
 assert 'result["p02_operational_mode"]["resume_requested"] = True' in s

def test_validation_jsonl_collision_fails_closed():
 s=(ROOT/'scripts/gpu/run_v81_real_rollout.py').read_text()
 assert 'args.output.with_suffix(".validation.jsonl").exists()' in s

def test_resume_does_not_construct_unused_gpu_learner():
 s=(ROOT/'scripts/gpu/run_v81_real_rollout.py').read_text()
 assert 'if args.resume is None' in s.split('learner = learner_cls(',1)[0][-120:]

def test_uniform_random_collection_cannot_overlap_gradient_updates():
 cmd=[sys.executable,str(ROOT/'scripts/gpu/run_v81_real_rollout.py'),
  '--algorithm','matd3','--baseline-mode','canonical_continuous',
  '--output','/tmp/synthetic_p02_1_test_no_output.json','--envs','4',
  '--uniform-warmup','65','--learning-starts','64']
 p=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
 assert p.returncode==2 and 'uniform-warmup' in p.stderr

def test_evaluator_includes_episode_level_observations_for_multiseed_ci():
 s=(ROOT/'scripts/gpu/episode_metrics_v87.py').read_text()
 assert 'out["episode_records"]' in s

def test_seed_cluster_bootstrap_reproducible():
 import numpy as np
 m=_module(ROOT/'scripts/gpu/p03_hierarchical_bootstrap.py')
 assert m.iqm([1,2,3,4]) == pytest.approx(2.5)
 sample={x:{k:np.array([float(x),float(x)+1.0])
            for k in m.METRICS} for x in (44,45,46)}
 a=m.summarize_seed_clusters(sample,reps=100,boot_seed=9)
 b=m.summarize_seed_clusters(sample,reps=100,boot_seed=9)
 assert a==b
 assert a['return']['iqm_of_training_seed_means']==pytest.approx(45.5)
 assert a['return']['training_seeds']==3
 assert a['return']['heldout_episodes_total']==6

def test_seed_cluster_rejects_single_seed_and_missing_episode_records(tmp_path):
 import numpy as np
 m=_module(ROOT/'scripts/gpu/p03_hierarchical_bootstrap.py')
 sample={44:{k:np.array([1.,2.]) for k in m.METRICS}}
 with pytest.raises(ValueError,match='seeds'):
  m.summarize_seed_clusters(sample,reps=100)
 path=tmp_path/'legacy_no_episode_records.json'
 path.write_text('{"heldout_evaluation":{"metrics":{},"eval_seed":10044}}')
 with pytest.raises(ValueError,match='Per-episode'):
  m.extract_record(path,44,10044,'final','matd3')

def test_all_python_numpy_and_torch_rng_restored():
 import numpy as np
 import random
 import torch
 m=_module(ROOT/'scripts/gpu/p02_run_state.py')
 random.seed(123);np.random.seed(123);torch.manual_seed(123)
 snap=m.capture_rng()
 first=(random.random(),float(np.random.rand()),float(torch.rand(1)))
 m.restore_rng(snap)
 second=(random.random(),float(np.random.rand()),float(torch.rand(1)))
 assert first==second
