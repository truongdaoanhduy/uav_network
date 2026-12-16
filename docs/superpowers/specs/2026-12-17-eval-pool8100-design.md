# V420 evaluation pool

The requested protocol is 8,100 simultaneously allocated Warp worlds per GPU,
100 episodes per checkpoint, and 1,000 simultaneous held-out worlds for the
validation-selected checkpoint. GPU workers run concurrently. Checkpoints 1–81
belong to GPU 0, 82–162 to GPU 1, and further checkpoints use additional waves.
Unused slots in a partial wave are padding and never contribute to a metric.

Use the canonical V420 actor, action adapter, real Warp world, first-terminal
probe, metric aggregation, model-selection order, and W&B/HF reporting path.
No training, world, reward, packet, power, FP32, or XY semantics change.

The existing sequential evaluator remains available for comparison and CPU
tests. CUDA defaults to the new pool. Allocate exactly 8,100 worlds per used
GPU; fail clearly on insufficient VRAM rather than quietly reducing capacity.
One GPU runs the selected policy with 1,000 held-out worlds concurrently;
held-out results are never used for selection.

Reproducibility requires more than reusing a scalar seed. Build the canonical
100-world validation bank once and copy its full initial state into each
cohort. Sensor kernels use zero-copy cohort views so the unchanged random
function receives its original local world index. All other simulation kernels
run on the full pool. Reuse canonical actor forwards through torch.func.vmap.
Validate actions against individual canonical agents and compare trajectories
and terminal metrics against sequential evaluation.

Put new implementation in scripts/eval_pool8100, outside both scientific
source digest namespaces. Change only the deferred evaluation entrypoint.
Keep original actor source checks and scenario locks intact. Record scheduling,
checkpoint hashes, seeds, pool size, and per-world identifiers in output files.

Alternatives: the historical V174 pool has obsolete scientific semantics;
81 separately stepped worlds would retain most launch overhead. A unified pool
with cohort-local sensor launches preserves paired randomness and batches the
expensive network/physics work.
