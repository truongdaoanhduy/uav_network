"""V137 red/green tests: frozen source, faithful eval x-axis, snapshot semantics, CI."""
import json
import math
import sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts/gpu"))
import v137_plot_checkpoint_curves as curves
from scripts.gpu import v135_locked_ds_pair_launcher as launcher

def make_result(tmp_path,alg="matd3",seed=44,envs=8,steps=(12,24),
                status="V84_ROLLOUT_COMPLETED",profile="v103"):
 p=tmp_path/(alg+"_"+str(seed)+".json")
 p.write_text(json.dumps(dict(algorithm=alg,seed=seed,envs=envs,
             baseline_mode="canonical_continuous",status=status,
             scenario_path=f"/dummy/scenario_{profile}_ds_only_1km.yaml")))
 with p.with_suffix(".validation.jsonl").open("w") as f:
  for st in steps:
   v={"vector_step":st,"true_transition_count":st*envs,
      "evaluation":{"deterministic":True,"completed_episodes":2,
        "eval_seed":20044,
        "metrics":{k:{"mean":float(st)/10+seed/100.0}
                   for k in curves.METRICS}}}
   f.write(json.dumps(v)+"\n")
 return p

def test_exact_transition_x_no_optimizer_updates_or_vector_only(tmp_path):
 p=make_result(tmp_path)
 x=curves.parse_run(f"matd3:44:v103:{p}")
 assert [r["x"] for r in x["rows"]]==[96,192]
 assert x["profile_verified_from_run_metadata"] is True
 assert x["training_seed"]==44

def test_single_seed_has_no_false_confidence_interval(tmp_path):
 p=make_result(tmp_path)
 r=curves.collect([curves.parse_run(f"matd3:44:v103:{p}")],"return")
 assert all(x["ci_lower"] is None and x["ci_upper"] is None and not x["ci_eligible"] for x in r)

def test_three_training_seeds_95_bootstrap(tmp_path):
 runs=[]
 for seed in [44,45,46]:
  p=make_result(tmp_path,seed=seed)
  runs.append(curves.parse_run(f"matd3:{seed}:v103:{p}"))
 out=curves.collect(runs,"return",bootstrap_seed=55,bootstrap_replicates=100)
 assert len(out)==2
 assert all(o["ci_eligible"] and o["n_independent_training_seeds"]==3 for o in out)
 assert all(o["ci_lower"]<=o["mean"]<=o["ci_upper"] for o in out)

def test_dont_mix_scenario_profiles(tmp_path):
 p=make_result(tmp_path)
 with pytest.raises(ValueError,match="scenario does not match"):
  curves.parse_run(f"matd3:44:v105:{p}")

def test_dont_plot_failure_or_unfinished(tmp_path):
 p=make_result(tmp_path,status="FAIL")
 with pytest.raises(ValueError,match="not completed"):
  curves.parse_run(f"matd3:44:v103:{p}")

def test_dont_pseudoreplicate_episodes(tmp_path):
 p=make_result(tmp_path)
 r=curves.parse_run(f"matd3:44:v103:{p}")
 assert len(curves.collect([r],"gcs_delivery_pct"))==2
 assert curves.collect([r],"gcs_delivery_pct")[0]["n_independent_training_seeds"]==1

def test_no_interpolation_missing_checkpoint(tmp_path):
 p1=make_result(tmp_path,seed=44,steps=(12,24,36))
 p2=make_result(tmp_path,seed=45,steps=(12,36))
 r=[curves.parse_run(f"matd3:44:v103:{p1}"),curves.parse_run(f"matd3:45:v103:{p2}")]
 assert [x["timesteps"] for x in curves.collect(r,"return")]==[96,288]

def test_external_anchors_exact_value(tmp_path):
 p=make_result(tmp_path)
 r=curves.collect([curves.parse_run(f"matd3:44:v103:{p}")],"return",anchor=(0,10))
 assert r[0]["mean"]==pytest.approx((1.2+.44)/10)

def test_snapshot_hash_is_verified(tmp_path):
 p=make_result(tmp_path)
 q=p.with_suffix(".validation.jsonl")
 rows=[json.loads(z) for z in q.read_text().splitlines()]
 snap=tmp_path/"raw.pt";snap.write_bytes(b"verified model bytes")
 for row in rows:
  row["model_snapshot_path"]=str(snap)
  row["model_snapshot_sha256"]=curves.sha_file(snap)
 q.write_text("".join(json.dumps(row)+"\n" for row in rows))
 assert len(curves.parse_run(f"matd3:44:v103:{p}",require_snapshots=True)["rows"])==2
 snap.write_bytes(b"tampered")
 with pytest.raises(ValueError,match="snapshot SHA mismatch"):
  curves.parse_run(f"matd3:44:v103:{p}",require_snapshots=True)

def test_launcher_plans_optin_snapshot_only_if_valid(tmp_path):
 from argparse import Namespace
 def args(**kw):
  d=dict(profile="v103",algorithm="masac",seed=44,envs=64,batch_size=128,
         steps=90,replay_capacity=4096,learning_starts=128,updates_per_step=1,
         log_interval=5,eval_episodes=0,eval_seed=10044,validation_seed=20044,
         validation_episodes=2,eval_interval=30,checkpoint_interval=0,
         uniform_warmup=0,save_checkpoint=tmp_path/"checkpoint.pt",resume=None,
         device="cuda:0",output=tmp_path/"run.json",save_validation_snapshots=True)
  d.update(kw);return Namespace(**d)
 cmd,info=launcher.create_plan(args())
 assert "--save-validation-snapshots" in cmd
 assert info["actor_file_sha256"]
 with pytest.raises(ValueError,match="requires eval interval"):
  launcher.create_plan(args(eval_interval=0))

def test_chart_can_be_emitted_without_fabricated_norm_or_CI(tmp_path):
 p1=make_result(tmp_path,alg="matd3")
 p2=make_result(tmp_path,alg="masac")
 target=tmp_path/"figs"
 rc=curves.main(["--run",f"matd3:44:v103:{p1}",
                 "--run",f"masac:44:v103:{p2}",
                 "--profile","v103","--output-dir",str(target)])
 assert rc==0
 data=json.loads((target/"curve_provenance.json").read_text())
 assert data["sample_efficiency_paper_quality"] is False
 assert data["normalized_return_anchor"] is None
 assert len(list(target.glob("*.png")))==4
 assert len(list(target.glob("*.svg")))==4
 assert all(x["ci_lower"] is None for x in data["rows"])

def test_exact_frozen_algorithms_scenarios_33():
 import hashlib
 frozen=json.loads((ROOT.parent/"reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json").read_text())["frozen33_hashes"]
 assert len(frozen)==33
 for rel,h in frozen.items():
  assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h
