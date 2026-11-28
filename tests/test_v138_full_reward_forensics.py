"""V138 per-step and full-optimizer lossless forensic compatibility."""
import gzip
import json
import sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts/gpu"))
import v138_forensic_journal as journal
import v138_live_metrics_bridge as bridge
from scripts.gpu import v135_locked_ds_pair_launcher as launcher

def test_reward_journal_tensor_correctness(tmp_path):
 torch=pytest.importorskip("torch")
 path=tmp_path/"x.reward.jsonl"
 log=journal.StepRewardJournal(path)
 log.capture(1,4,torch.tensor([1.,-2.,3.,0.]))
 log.capture(2,4,torch.tensor([2.,2.,-2.,-2.]))
 log.close()
 rows=[json.loads(x) for x in path.read_text().splitlines()]
 assert len(rows)==2
 assert rows[0]["true_transition_count"]==4
 assert rows[0]["reward_sum"]==2
 assert rows[0]["reward_sum_sq"]==14
 assert rows[0]["reward_std"]==pytest.approx((14/4-(2/4)**2)**.5)
 assert rows[0]["negative_reward_rows"]==1

def test_reward_journal_nonmonotonic(tmp_path):
 torch=pytest.importorskip("torch")
 j=journal.StepRewardJournal(tmp_path/"reward.jsonl")
 j.capture(1,2,torch.tensor([1.,2.]))
 with pytest.raises(ValueError,match="non-monotonic"):
  j.capture(1,2,torch.tensor([1.,2.]))
 j.close()

def test_optimizer_journal_never_rewrite(tmp_path):
 path=tmp_path/"opt.jsonl"
 j=journal.ForensicJournal(path)
 j.capture(1,4,1,{"critic_loss":1.5})
 j.close()
 assert json.loads(path.read_text())["optimizer_step"]==1
 with pytest.raises(FileExistsError):
  journal.ForensicJournal(path)

def test_optimizer_journal_nonfinite(tmp_path):
 j=journal.ForensicJournal(tmp_path/"opt.jsonl")
 with pytest.raises(FloatingPointError):
  j.capture(1,4,1,{"critic_loss":float("nan")})
 j.close()

def test_observer_optim_reward_live_from_actual_files(tmp_path):
 p=tmp_path/"run.json"
 p.write_text(json.dumps({"status":"V84_ROLLOUT_COMPLETED","algorithm":"matd3","envs":4}))
 p.with_suffix(".reward.jsonl").write_text(json.dumps({
  "vector_step":1,"true_transition_count":4,"reward_sum":2.,
  "reward_sum_sq":5.,"reward_mean":.5,"reward_std":1.})+"\n")
 p.with_suffix(".optimizer.jsonl").write_text(json.dumps({
  "vector_step":1,"true_transition_count":4,"optimizer_step":1,
  "metrics":{"critic_loss":2.}})+"\n")
 obj=bridge.Observer(p,algorithm="matd3",profile="v103",seed=44,
    envs=4,run_id="verify11",spool=tmp_path/"spool",
    hf_mode="local",chunk_records=1)
 assert obj.poll()==2
 out=obj.finish()
 assert out["event_counts"]=={"train":0,"eval":0,"optimizer":1,"reward":1}
 assert out["hf_archive_part_count"]==2
 for file in (tmp_path/"spool/hf_archives").glob("*.gz"):
  assert gzip.decompress(file.read_bytes())
 assert "hf_upload_error_types" in out

def test_immutable_optimizer_capture_no_mutation(tmp_path):
 import torch
 x=torch.tensor([1.,2.])
 p=tmp_path/"reward.jsonl"
 j=journal.StepRewardJournal(p)
 j.capture(1,2,x);j.close()
 assert torch.equal(x,torch.tensor([1.,2.]))

def test_no_live_api_credentials_on_host(monkeypatch,tmp_path):
 monkeypatch.delenv("WANDB_API_KEY",raising=False)
 monkeypatch.delenv("HF_TOKEN",raising=False)
 with pytest.raises(RuntimeError,match="WANDB_API_KEY"):
  bridge.WandbSink("online",{},tmp_path/"w","org","proj","v138id11")
 with pytest.raises(RuntimeError,match="HF_TOKEN"):
  bridge.HFArchive("upload",tmp_path/"hf","duy95/x","runs/x")

def test_source_runner_launcher_optin_forensics():
 r=(ROOT/"scripts/gpu/run_v81_real_rollout.py").read_text()
 l=(ROOT/"scripts/gpu/v135_locked_ds_pair_launcher.py").read_text()
 for x in ("--forensic-optimizer-log","--forensic-reward-log"):
  assert x in r and x in l
 assert len(r.splitlines())<=500
