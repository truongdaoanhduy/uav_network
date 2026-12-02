# V226 — Kaggle scriptVersionId=377221285: root cause and minimally scoped fix

Source URL: https://www.kaggle.com/code/ewklfjala/notebook7f42766ffc?scriptVersionId=377221285

## Exact evidence from Kaggle Logs (2026-12-02)

- `Version 1 failed to run after 218.7s`.
- Source checked out: `bb707ccfaed6cefcf23f62f171340f1f1a474616` (the V225 notebook).
- `pip install -r requirements.txt` finished and returned to the next statement.
- At **notebook cell In[3], line 11**, Kaggle threw:
  `CalledProcessError: Command ['/usr/bin/python3', '-m', 'pip', 'check'] returned non-zero exit status 1.`
- The `pip check` global environment validation reported unrelated Kaggle preinstalled package conflicts, including:
  `torchvision 0.26.0+cu130` demands `torch==2.11.0` but the frozen UAV project deliberately installs `torch==2.7.1+cu118`;
  `ydata-profiling` vs `matplotlib==3.10.9`; `google-colab` vs `jupyter-server`, `pandas`, `requests`; `dopamine-rl` vs `gym`; `gradio` vs `pillow`; `ydf` vs `protobuf`.
- No evidence of any optimizer step, CUDA Warp training, Val100 or Test1000 in that Kaggle run. This is **not** the V195 completed-episode overshoot exception and **not** MATD3 Tanh saturation.

## V226 source-only and notebook bootstrap fix

1. Preserves all V225 learner, V157 scenario, action dimensions, MATD3 losses, reward, and full-FP32 constants.
2. After successful `pip install -r requirements.txt`, `scripts/gpu/v226_dependency_gate.py` **fails closed on the exact project-critical distributions and import path**, including Torch CUDA 11.8, Warp 1.18 CUDA12, logging, and `zhang_xue.gpu.mission_v80`.
3. Runs global `pip check` only as an **advisory capture** into `V226_host_pip_check_advisory.log`, without killing the notebook on unrelated Kaggle packages. Does not uninstall Kaggle stock packages or weaken actual model import failures.
4. Notebook keeps the V225 trainer / dual-GPU 4096-world grouped checkpoint pool / paired Val100 / best-only Test1000. Uses a unique W&B run ID per fresh execution so reruns cannot conflate tracking histories.
5. Notebook pins SHA of this isolated experiment source branch and rejects unexpected code drift.

This patch fixes the **observed cell In[3] failure**, but is not proof a new Kaggle 20k run has finished. Required follow-up: run exact V226 notebook on Kaggle T4x2 with permitted secrets and verify outputs `V226_FULLFLOW_STATUS.json`, `result.dual_gpu_pool.json`, `heldout_test1000.immutable.json` before claiming completed full flow.
