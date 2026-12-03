#!/usr/bin/env python3
"""Matched bounded GPU ablation, with immutable source fingerprint and training logs."""
from pathlib import Path
import argparse,subprocess,os,json,sys,time,hashlib,statistics
ROOT=Path("/workspace/v229_audit/source")
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from scripts.gpu.v211_gpu_preprocessing_probe import plan_command
BASE=Path("/workspace/v243_lastnorm")
ALLOWED=("ln","rms","bn")
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--variants",nargs="+",choices=ALLOWED,required=True)
 p.add_argument("--steps",type=int,choices=(240,1000),default=240)
 x=p.parse_args()
 for variant in x.variants:
  out=BASE/("T%d_%s"%(x.steps,variant))
  if out.exists():raise FileExistsError(out)
  out.mkdir(parents=True)
  cmd,meta=plan_command(algorithm="matd3",mode="raw",output_dir=out,steps=x.steps,
                         actor_lr=.0003,policy_delay=2)
  cmd[1]=str(BASE/"v243_entrypoint.py")
  def setting(flag,value):
   assert flag in cmd,flag
   cmd[cmd.index(flag)+1]=str(value)
  setting("--envs",256)
  setting("--learning-starts",32768)
  setting("--uniform-warmup-transitions",32768)
  setting("--replay-capacity",65536)
  setting("--updates-per-step",4)
  assert cmd[cmd.index("--batch-size")+1]=="2048"
  assert cmd[cmd.index("--replay-backend")+1]=="cuda_compact_fp32"
  assert cmd[cmd.index("--fp32-matmul-precision")+1]=="highest"
  assert cmd[cmd.index("--seed")+1]=="44"
  assert cmd[cmd.index("--scenario")+1].endswith("scenario_v157_ds_only_1km_step1000.yaml")
  env=os.environ.copy()
  env.update(WANDB_MODE="disabled",V214_LOG_DIR=str(out),V243_FINAL_NORM=variant,
       CUDA_VISIBLE_DEVICES="0",NVIDIA_TF32_OVERRIDE="0",UAV_V218_ACCEL_MODE="0",
       UAV_V215_DISK_MODE="0",UAV_V215_DISK_PENALTY_WEIGHT="0",
       PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/"research/zhang_xue/src"))
  provenance={"mode":variant,"experimental":variant!="vanilla","algorithm":"MATD3 independent x6",
     "experimental_arch":"Linear-BN-ReLU 553-256; Linear-BN-ReLU 256-256; post_norm LN/RMS/BN; Linear 256-2; canonical tanh; NO residual",
     "last_norm_only_difference":True,
     "target_actor_bn_running_buffers_copied":True,
     "not_vanilla":True,
     "seed":44,"envs":256,"batch_size":2048,"update_per_vector_step":4,"replay_fp32_rows":65536,
     "warmup_transition_rows":32768,"learning_starts":32768,"learning_rate":.0003,
     "policy_delay":2,"training_target_episodes":20000,"bounded_vector_steps":x.steps,
     "not_full_training":True,"not_val100_test1000":True,
     "allow_tf32":False,"amp":False,
     "bmm_fallback_for_norm_ensemble":True,
     "baseline_source_sha256":digest(ROOT/"uav_network/algorithms/baselines/canonical_continuous.py"),
     "scenario_sha256":digest(ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"),
     "experimental_entrypoint_sha256":digest(BASE/"v243_entrypoint.py"),
     "command":cmd,"test_note":"ActorBank's vanilla config keys are BASE metadata; actual architecture is described by this independent experimental provenance sidecar."}
  (out/"EXPERIMENTAL_ACTUAL_ARCHITECTURE.json").write_text(json.dumps(provenance,indent=2)+"\n")
  print("START",variant,"STEPS",x.steps,"CUDA",flush=True)
  t=time.perf_counter()
  with (out/"console.log").open("w") as log:
   result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  elapsed=time.perf_counter()-t
  statuspath=out/"bounded_result.json"
  status=json.loads(statuspath.read_text()) if statuspath.exists() else {}
  controls=(result.returncode==1 and status.get("world_steps")==x.steps
            and status.get("updates")==4*(x.steps-127)
            and status.get("true_transition_count")==256*x.steps
            and status.get("v183_replay_backend")=="cuda_compact_fp32"
            and str(status.get("error","")).startswith("Training episode goal unmet by max vector steps:"))
  gradient_file=out/"critic_action_gradient.jsonl"
  grad=[json.loads(q) for q in gradient_file.read_text().splitlines()] if gradient_file.exists() else []
  byupdate={str(row["updates"]):{
     k:row.get(k) for k in ("mean_abs_z","saturation_099","tanh_jac_mean","dq1_da_abs_mean","dQ1_dz_abs_mean","q1_outward_frac")}
     for row in grad}
  shield_file=out/"world_shield_layers.jsonl"
  shields=[json.loads(q) for q in shield_file.read_text().splitlines()] if shield_file.exists() else []
  num=lambda k: {str(row["vector_step"]):row.get(k) for row in shields}
  summary=dict(mode=variant,steps=x.steps,elapsed_seconds=elapsed,exit_code=result.returncode,
    expected_bounded_exit_ok=controls,world_steps=status.get("world_steps"),
    optimizer_updates=status.get("updates"),training_episodes_completed=status.get("training_episodes_completed"),
    probe_by_optimizer_update=byupdate,
    shield_interventions_by_step=num("shield_intervention_fraction_1e3"),
    shield_correction_by_step=num("shield_correction_l2_over_vmax"),
    error=status.get("error"),
    console_tail=(out/"console.log").read_text()[-2000:] if not controls else None)
  (out/"SUMMARY.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
  print("END",variant,"OK",controls,"SECONDS",round(elapsed,2),"U448",byupdate.get("448"),flush=True)
  if not controls:raise RuntimeError("Pilot failed: "+str(out))
if __name__=="__main__":main()
