#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/V413_FULL_FLOW_VERIFICATION_20261214
SRC=/root/V413_P3_WORK_20261214/source
PY=/root/uav_e2e_gpu_audit_venv_20261212/bin/python
export PYTHONPATH=.:research/zhang_xue/src
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
cd "$SRC"
algo="${1:?matd3 or masac}"
device="${2:-cpu}"
tag="${device/:/_}"
obs="${3:-91}"
if [[ "$device" == cpu ]]; then
  envs=8; T=20; batch=16; eval_envs=2
else
  envs=64; T=20; batch=128; eval_envs=8
fi
ckpt="$ROOT/checkpoints/${algo}_${tag}_obs${obs}"
mkdir -p "$ckpt"
base=(--algo "$algo" --mode single_gpu --device "$device" --use-warp-world
    --num-envs "$envs" --replay-steps-per-env "$T" --boundary-capacity 256
    --batch-size "$batch" --utd 1 --warmup-outer-steps 2 --horizon 6
    --obs-dim "$obs" --cont-dim 5 --disc-dim 8
    --eval-envs "$eval_envs" --eval-interval 4 --eval-horizon 6
    --eval-tail-silent-steps 2 --log-interval 2
    --checkpoint-dir "$ckpt" --checkpoint-interval 4 --save-full-checkpoint)
initial="$ROOT/evidence_${device%%:*}/03_TRAIN_${algo}_${tag}_obs${obs}.log"
if [[ "$device" == cuda:* ]]; then initial="$ROOT/evidence_cuda/05_TRAIN_${algo}_${tag}_obs${obs}.log"; fi
echo "BEGIN_REAL_WARP_TRAINING algorithm=$algo device=$device obs_dim=$obs" | tee "$initial"
"$PY" baselines_clean/unified_e2e_train_eval_2xt4.py "${base[@]}" --outer-steps 8 2>&1 | tee -a "$initial"
full="$ckpt/${algo}_seed44_E${envs}_T${T}_${device%%:*}_full_session.pt"
test -s "$full"
resume="${initial%.log}_RESUME.log"
echo "BEGIN_REAL_WARP_CHECKPOINT_RESUME $full" | tee "$resume"
"$PY" baselines_clean/unified_e2e_train_eval_2xt4.py "${base[@]}" --outer-steps 12 --resume-from "$full" 2>&1 | tee -a "$resume"
CKPT_DIR="$ckpt" TRAIN_ALGO="$algo" TRAIN_ENVS="$envs" TRAIN_T="$T" TRAIN_DEVICE="${device%%:*}" "$PY" - <<'PY'
import os,json
from pathlib import Path
c=Path(os.environ['CKPT_DIR'])
tag=f"{os.environ['TRAIN_ALGO']}_seed44_E{os.environ['TRAIN_ENVS']}_T{os.environ['TRAIN_T']}_{os.environ['TRAIN_DEVICE']}"
s=json.loads((c/f"{tag}_manifest.json").read_text())
assert s['source_mode']=='real_neighbor82',s
assert s['exact_resume_supported'] is True,s
assert s['completed_outer_steps']==12,s
assert s['completed_updates']>=9,s
assert (c/f"{tag}_full_session.pt").stat().st_size>0
print('REAL_WARP_TRAINING_FULL_CHECKPOINT_AND_RESUME_PASS',json.dumps({k:s.get(k) for k in ['algo','source_mode','completed_outer_steps','completed_updates','exact_resume_supported']}))
PY
