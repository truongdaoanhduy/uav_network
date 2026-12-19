# Current full flow — V424 H1

Use [README.md](README.md) and `python -m scripts.presets.selected_v424`.
The active configuration is `configs/baselines/selected_v424.yaml`.

The former V313 command and retired `train_fullflow.py` are historical;
recover them from Git history for a historical reproduction.

1. Install the pinned CPU or Vast GPU profile with `bash setup.sh`.
2. Run `bash setup.sh --check-only` and `bash setup.sh --qa`.
3. Train MATD3 or MASAC in a fresh directory; enable `--save-full-checkpoint`
   when a final or handled-SIGTERM `session.pt` is required.
4. Finalize the Actor100 and training Top20 banks.
5. Run deferred paired Val100 over both candidate sources and held-out
   Test1000 on the validation winner. Keep Top20 actors out of convergence plots.
6. Review local metrics and optional delivery receipts.

For the reduced diagnostic flow use `--profile smoke --device cpu`.
Production requires CUDA and retains E1024/B2048/replay1M/UTD4/horizon400.
