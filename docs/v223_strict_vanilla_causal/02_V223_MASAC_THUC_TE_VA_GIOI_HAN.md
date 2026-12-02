# V223 — MASAC Original: phải phân biệt logits, actions, projected velocities và reward

RTX3060 V157 FP32, original MASAC code untouched.

| T1000 metric | Verified value | Measurement |
|---|---:|---|
| Deterministic Gaussian mean pre-tanh component saturation | **0%** | actor-only checkpoint, 64 fixed initial worlds |
| Mean absolute z | 0.3999114 | actor-only checkpoint |
| Mean tanh derivative | 0.8283889 | actor-only checkpoint |
| Alpha mean after 3492 optimizer updates | 0.0706512 | bounded_result.optimizer.jsonl |
| Actual sampled / exploration commanded velocity 2D vectors outside unit disk at world step1000 | **23.71%** | world_shield_layers.jsonl |
| Actual shield velocity correction frequency at world step1000 (threshold1e−3) | **36.78%** | world_shield_layers.jsonl |
| Val100 T1000 return | −98.9529 | 100 heldout worlds seed144044 |
| Val100 delivery | 39.20% | 100 heldout worlds |
| Val100 coverage | 40.1167% | 100 heldout worlds |
| Safety failures | 0 | 100 heldout worlds |

Deterministic mean action is not a complete description of the SAC *sampled action distribution*. 0% mean tanh saturation does NOT mean none of the stochastic actions clip against the disk or trigger the safety shield. If users choose plain MASAC as reference, log all these quantities in research plots rather than touting a complete physics fix. MATD3 V157 original T1000 Val100 return−159.822, delivery32.733%, coverage38.25%, coordinate tanh sat100% on the same 64-world probe.

**Source freeze**: original canonical_continuous.py SHA256 b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135; original V157 YAML SHA256 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530.

**Untested future**: 20k episodes full original and 5–10 train seeds. The prepared script V223_PREPARED_UNEXECUTED_20K_STRICT_VANILLA.sh has exact runnable commands but is not evidence of execution. Do not silently modify vanilla MATD3/MASAC actor, critic, optimizer or objective to obtain prettier saturation curves.
