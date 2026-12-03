#!/usr/bin/env python3
"""Create auditable V243 code, training logs, validation and checksum bundle."""
from pathlib import Path
import json,hashlib,zipfile,subprocess
B=Path("/workspace/v243_lastnorm")
ROOT=Path("/workspace/v229_audit/source")
KINDS=("ln","rms","bn")
NAMES={"ln":"LayerNorm","rms":"RMSNorm","bn":"BatchNorm"}
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    assert commit=="17091b72c8908b33531d981f3edd65820c1a65fc"
    assert not subprocess.check_output(["git","-C",str(ROOT),"status","--porcelain"],text=True).strip()
    val=read(B/"PAIRED_VAL100_6CHECKPOINTS.json")
    assert len(val["rows"])==6 and val["initial_parity"]["initial_common_states_exact_match"]
    lines=[
      "# V243 GPU MATD3: Compare FINAL LayerNorm vs RMSNorm vs BatchNorm",
      "All models: Linear 553->256, BatchNorm, ReLU, Linear 256->256, BatchNorm, ReLU, selected final norm, Linear 256->2, tanh. NO residual blocks.",
      "One Vast RTX3060Ti 8GiB. Source commit "+commit+". Seed 44 training, seed100044 deterministic paired Val100, FP32, E256, batch2048, U4, replay R65536, uniform warmup 32768; MATD3 independent 6 UAVs and unchanged original Critics, original frozen V157 scenario.",
      "",
      "## Short pilot T240: saturation on genuine replay mini-batch at update 448",
      "| Final norm | Saturation >0.99 | Mean abs pre-tanh | Mean tanh derivative |",
      "|---|---:|---:|---:|"]
    progress={}
    for kind in KINDS:
      s240=read(B/f"T240_{kind}/SUMMARY.json")
      s1000=read(B/f"T1000_{kind}/SUMMARY.json")
      assert s240["expected_bounded_exit_ok"] and s240["optimizer_updates"]==452
      assert s1000["expected_bounded_exit_ok"] and s1000["optimizer_updates"]==3492
      assert s1000["training_episodes_completed"]==256
      row=s240["probe_by_optimizer_update"]["448"]
      lines.append(f"| {NAMES[kind]} | {row['saturation_099']*100:.2f}% | {row['mean_abs_z']:.3f} | {row['tanh_jac_mean']:.6f} |")
      progress[kind]=json.loads((B/f"T1000_{kind}/bounded_result.progress.jsonl").read_text().splitlines()[-1])
    lines+=["",
      "## T1000: completed 256 TRAINING episodes per mode (NOT validation)",
      "| Final norm | Return | Delivery % | Coverage % | Shield cost |",
      "|---|---:|---:|---:|---:|"]
    for kind in KINDS:
      x=progress[kind]
      lines.append(f"| {NAMES[kind]} | {x['train_episode_return_mean']:.3f} | {x['train_episode_delivery_pct_mean']:.3f} | {x['train_episode_coverage_pct_mean']:.3f} | {x['shield_cost_mean']:.5f} |")
    lines+=["",
      "## Paired held-out Val100 seed100044 (100 deterministic complete episodes per checkpoint)",
      "| Final norm | Step | Return | Delivery % | Coverage % | Discovery % | Saturation % on 64 initial V157 observations |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for kind in KINDS:
      for step in (0,1000):
        x=next(x for x in val["rows"] if x["name"]==kind and x["step"]==step)
        assert x["evaluation"]["completed_episodes"]==100 and x["evaluation"]["eval_seed"]==100044
        assert x["evaluation"]["deterministic"] is True
        ck=B/f"T1000_{kind}/actors/actor_step{step:08d}.pt"
        assert ck.is_file() and digest(ck)==x["sha256"]
        lines.append(f"| {NAMES[kind]} | {step} | {x['return']:.3f} | {x['delivery_pct']:.2f} | {x['coverage_pct']:.2f} | {x['discovery_pct']:.2f} | {x['sat99_pct_initial64']:.2f} |")
    best=val["best_trained_by_canonical_validation_rank"]
    allbest=val["best_all_by_canonical_validation_rank"]
    lines+=["",f"**Best trained by canonical validation rank:** {NAMES[best['name']]} at step {best['step']}.",
             f"**Best among initial and trained snapshots:** {NAMES[allbest['name']]} at step {allbest['step']}.",
             "",
             "One seed, a short 256-episode training pilot, not full Train20k. Test1000 never used. T240 saturation samples and T1000 initial-world probes come from DIFFERENT observation distributions. Critic, scenario and vanilla source not modified. Running statistics of online Actors are copied to target Actors at Polyak updates; action collection uses eval-mode BatchNorm. No residual blocks were added."]
    report=B/"BAO_CAO_KET_QUA_V243.md"
    report.write_text("\n".join(lines)+"\n")
    files=[
      (B/"v243_actor.py","source/v243_actor.py"),
      (B/"v243_entrypoint.py","source/v243_entrypoint.py"),
      (B/"driver.py","source/driver.py"),
      (B/"val100.py","source/val100.py"),
      (B/"make_evidence.py","source/make_evidence.py"),
      (report,"BAO_CAO_KET_QUA_V243.md"),
      (B/"PAIRED_VAL100_6CHECKPOINTS.json","validation/PAIRED_VAL100_6CHECKPOINTS.json"),
      (B/"T240_MASTER.log","logs/T240_MASTER.log"),
      (B/"T1000_MASTER.log","logs/T1000_MASTER.log"),
      (B/"VAL100_MASTER.log","logs/VAL100_MASTER.log")]
    for kind in KINDS:
      for step in (240,1000):
        d=B/f"T{step}_{kind}"
        for fn in ("EXPERIMENTAL_ACTUAL_ARCHITECTURE.json","SUMMARY.json","critic_action_gradient.jsonl","world_shield_layers.jsonl","bounded_result.progress.jsonl","bounded_result.optimizer.jsonl","bounded_result.episodes.jsonl","console.log"):
          p=d/fn
          if p.is_file():files.append((p,f"T{step}_{kind}/{fn}"))
      for step in (0,1000):
        ck=B/f"T1000_{kind}/actors/actor_step{step:08d}.pt"
        q=B/f"actor_{kind}_{step}.sha256"
        q.write_text(f"{digest(ck)}  {ck}\n")
        files.append((q,f"checkpoint_hashes/{q.name}"))
    man=B/"SHA256SUMS.txt"
    man.write_text("".join(f"{digest(p)}  {arc}\n" for p,arc in files))
    files.append((man,"SHA256SUMS.txt"))
    zpath=B/"V243_MATD3_LASTNORM_LN_RMS_BN_GPU_EVIDENCE_20261203.zip"
    with zipfile.ZipFile(zpath,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
      for p,arc in files:z.write(p,arcname=arc)
    with zipfile.ZipFile(zpath) as z:
      assert z.testzip() is None
      assert len(z.namelist())==len(files)
    print("EVIDENCE_ZIP",zpath,"SHA256",digest(zpath),"BYTES",zpath.stat().st_size,"FILES",len(files))
    print(report.read_text())
if __name__=="__main__":main()
