"""V138 fail-closed logging tests; no real remote W&B/HF API actions."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts/gpu"))
import v138_live_metrics_bridge as m
import v138_launch_observed as launch

class FakeWandb:
 def __init__(self):
  self.history=[];self.metrics=[];self.finished=False;self.url="offline:test"
 def define_metric(self,*args,**kwargs):self.metrics.append((args,kwargs))
 def log(self,data):self.history.append(data)
 def finish(self):self.finished=True

class FakeHF:
 def __init__(self,private=False):self.private=private;self.ops=[]
 def repo_info(self,**kwargs):return SimpleNamespace(private=self.private)
 def upload_file(self,**kwargs):
  self.ops.append(kwargs)
  return SimpleNamespace(oid="a"*40)

def train(step=2,envs=8):
 return dict(vector_step=step,true_transition_count=step*envs,mean_reward=0.25,
             training_reward_mean=0.24,shield_cost_mean=0.01,episodes_ended=2,
             cumulative_episode_count=3,termination_reason_counts={"safety_failed":0},
             safety_failure_type_counts={"invalid_action":0},
             updates=[{"critic_loss":1.0,"actor_grad_norm":0.04},
                      {"critic_loss":3.0,"actor_grad_norm":0.06}])

def eva(step=2,envs=8):
 return dict(vector_step=step,true_transition_count=step*envs,
             evaluation={"deterministic":True,"eval_seed":20044,
             "completed_episodes":4,
             "metrics":{k:{"mean":float(i+1)} for i,k in enumerate(m.METRICS)}})

def test_training_axis_and_optimizer_reduction():
 out=m.progression(train(),8)
 assert out["train/env_transitions"]==16
 assert out["optimizer/critic_loss"]==2.0
 assert out["optimizer/actor_grad_norm"]==pytest.approx(.05)

def test_training_axis_not_vector_steps():
 with pytest.raises(ValueError,match="axis"):
  m.progression({**train(),"true_transition_count":2},8)

def test_training_nan_blocked():
 row=train();row["mean_reward"]=float("nan")
 with pytest.raises(ValueError,match="finite"):m.progression(row,8)

def test_eval_deterministic_and_raw_mean():
 out=m.validation(eva(),8)
 assert out["eval/return"]==1.0
 assert out["eval/env_transitions"]==16
 assert out["eval/gcs_delivery_pct"]==2.0

def test_no_stochastic_eval():
 row=eva();row["evaluation"]["deterministic"]=False
 with pytest.raises(ValueError,match="deterministic"):m.validation(row,8)

def test_hf_rejects_credentials():
 with pytest.raises(ValueError,match="secret"):
  m.ensure_safe_record({"api_key":"never-publish"})
 with pytest.raises(ValueError,match="token"):
  m.ensure_safe_record({"note":"hf_"+"a"*34})

def test_hub_archive_immutable_local_sha(tmp_path):
 store=m.HFArchive("local",tmp_path/"raw","duy95/uav-search-diagnostics",
                    "runs/testrun/phase2/v103/matd3/seed-44",chunk_records=2)
 for i in (1,2,3):store.append("train",json.dumps({"vector_step":i,"mean_reward":.2}))
 store.finish()
 assert len(store.parts)==2
 assert [p["records"] for p in store.parts]==[2,1]
 for p in store.parts:
  path=tmp_path/"raw"/p["name"]
  assert hashlib.sha256(path.read_bytes()).hexdigest()==p["sha256"]
  assert len(gzip.decompress(path.read_bytes()).splitlines())==p["records"]
 assert not any(x["hf_uploaded"] for x in store.parts)

def test_hub_reject_wrong_visibility_keeps_local(tmp_path):
 api=FakeHF(private=True)
 store=m.HFArchive("upload",tmp_path/"parts","duy95/uav-search-diagnostics",
           "runs/testrun/phase2/v103/masac/seed-44",chunk_records=1,
           client=api,verify=False)
 store.append("train",json.dumps({"vector_step":1}))
 assert len(store.parts)==1 and not store.parts[0]["hf_uploaded"]
 assert store.errors[0]["error_type"]=="RuntimeError"
 assert api.ops==[]

def test_hub_mock_valid_upload_contract(tmp_path):
 api=FakeHF(private=False)
 store=m.HFArchive("upload",tmp_path/"parts","duy95/uav-search-diagnostics",
           "runs/testrun/phase2/v103/masac/seed-44",chunk_records=1,
           client=api,verify=False)
 store.append("eval",json.dumps({"vector_step":1}))
 assert len(api.ops)==1
 assert api.ops[0]["repo_type"]=="dataset"
 assert api.ops[0]["path_in_repo"].endswith("eval-000001.jsonl.gz")
 assert store.parts[0]["hf_uploaded"] is True

def test_tail_partial_lines_not_processed(tmp_path):
 file=tmp_path/"sample.jsonl"
 t=m.JSONLTail(file)
 file.write_bytes(b'{"x":1}\n{"x":')
 assert t.read()==['{"x":1}']
 with file.open("ab") as f:f.write(b'2}\n')
 assert t.read()==['{"x":2}']

def test_observer_mock_run_is_live_and_returns_hf_index(tmp_path):
 run=tmp_path/"r.json"
 run.write_text(json.dumps({"status":"V84_ROLLOUT_COMPLETED","algorithm":"matd3","envs":8}))
 run.with_suffix(".progress.jsonl").write_text(json.dumps(train())+"\n")
 run.with_suffix(".validation.jsonl").write_text(json.dumps(eva())+"\n")
 fake=FakeWandb()
 obj=m.Observer(run,algorithm="matd3",profile="v103",seed=44,envs=8,
        run_id="safe0011",spool=tmp_path/"monitor",wandb_mode="offline",
        hf_mode="local",chunk_records=1,wb_client=fake)
 assert obj.poll()==2
 report=obj.finish()
 assert report["event_counts"]=={"train":1,"eval":1,"optimizer":0,"reward":0}
 assert len(fake.history)==2 and fake.finished
 assert report["hf_archive_part_count"]==2
 assert report["hf_uploaded_parts"]==0
 assert report["training_status"]=="V84_ROLLOUT_COMPLETED"

def test_non_monotonic_x_rejected(tmp_path):
 run=tmp_path/"t.json"
 run.with_suffix(".progress.jsonl").write_text(json.dumps(train())+"\n"+json.dumps(train())+"\n")
 obj=m.Observer(run,algorithm="matd3",profile="v103",seed=44,envs=8,
       run_id="safe0012",spool=tmp_path/"monitor",hf_mode="local")
 with pytest.raises(ValueError,match="non-monotonic"):obj.poll()

def test_online_modes_require_credentials(monkeypatch,tmp_path):
 monkeypatch.delenv("HF_TOKEN",raising=False)
 monkeypatch.delenv("WANDB_API_KEY",raising=False)
 with pytest.raises(RuntimeError,match="WANDB_API_KEY"):
  m.WandbSink("online",{} ,tmp_path/"w","x","proj","abcdefgh")
 with pytest.raises(RuntimeError,match="HF_TOKEN"):
  m.HFArchive("upload",tmp_path/"h","duy95/x","runs/safe0001/test")

def test_identity_requires_new_run():
 with pytest.raises(ValueError,match="bad run id"):
  m.Observer("unused.json",algorithm="masac",profile="v103",seed=44,envs=8,
      run_id="../danger",spool="/tmp/v138_bad_identity_test")

def test_launcher_extracts_cli():
 values=["--profile","v105","--algorithm","matd3","--seed","44","--envs","64"]
 assert launch.value(values,"--algorithm")=="matd3"
 with pytest.raises(ValueError,match="absent"):
  launch.value(values,"--output")
