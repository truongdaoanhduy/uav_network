"""D5-07: secondary 2×T4 runner must actually instantiate 92D Xue/Zhang ABI."""
import torch
from baselines_clean.fast_train_eval_2xt4 import _make_env, build_parser

def test_secondary_runner_propagates_92d_obs_schema_cpu():
    args=build_parser().parse_args(["--obs-dim","92","--cont-dim","5"])
    w=_make_env(use_warp=True,num_envs=1,obs_dim=args.obs_dim,
        cont_dim=args.cont_dim,disc_dim=args.disc_dim,horizon=8,
        device=torch.device("cpu"),seed=44)
    assert w.obs_dim==92
    assert w.obs_schema_v404=="v404_92d_xue_zhang"
