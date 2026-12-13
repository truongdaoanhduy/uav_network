"""V161 regression gates for held-out interop, GPU-only configuration guard, delayed TD3 update."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_eval_uses_torch_borrowed_stream_for_warp_step():
    """The held-out evaluator must own the same stream as the action on GPU."""
    p=ROOT/"scripts/gpu/episode_metrics_v87.py"
    fn=next(x for x in ast.parse(p.read_text()).body
            if isinstance(x,ast.FunctionDef) and x.name=="evaluate_policy_heldout")
    code=ast.get_source_segment(p.read_text(),fn)
    assert "wp.stream_from_torch(torch.cuda.current_stream(act_cont.device))" in code
    assert "with wp.ScopedStream(_wp_stream):" in code
    # Check the AST, not a raw string: comments/docstrings can mention world.step().
    step_calls=[n for n in ast.walk(fn)
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                and n.func.attr=="step" and isinstance(n.func.value,ast.Name)
                and n.func.value.id=="world"]
    assert len(step_calls)==2  # CUDA and CPU world.step paths
    # The GPU call must be INSIDE the active Warp scope (not merely later in a string).
    scoped_blocks=[w for w in ast.walk(fn)
                   if isinstance(w,ast.With)
                   and any(isinstance(i.context_expr,ast.Call)
                           and isinstance(i.context_expr.func,ast.Attribute)
                           and i.context_expr.func.attr=="ScopedStream"
                           for i in w.items)]
    assert any(any(call in ast.walk(w) for call in step_calls) for w in scoped_blocks)


def test_direct_constructed_gpu_params_v401_tp_unlatch_optin_is_supported():
    """D3-06: genuine live GCS belief, default false remains V395 compatible."""
    from zhang_xue.gpu.mission_v79 import GPUWorldV79Params
    assert GPUWorldV79Params(enable_tp_unlatch=True).validate() is None
    assert GPUWorldV79Params(enable_tp_unlatch=False).validate() is None
    with pytest.raises(ValueError,match="boolean|bool"):
        GPUWorldV79Params(enable_tp_unlatch=1).validate()


def test_masked_matd3_actual_actor_and_polyak_path_after_two_updates():
    """The real V147 branch must update critic at step1 and actor + target at step2."""
    import torch
    from uav_network.algorithms.baselines.v147_masked_continuous import CanonicalContinuousMATD3
    from uav_network.algorithms.configuration.loader import load_learner_config
    cfg=load_learner_config(ROOT/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml")
    cfg.world.num_uavs=2
    cfg.matd3.hidden_sizes=[16,16]
    assert cfg.matd3.policy_delay==2
    learner=CanonicalContinuousMATD3(cfg,553,1106,device="cpu")
    torch.manual_seed(321)
    obs=torch.randn(8,2,553)
    obs[:,:,9]=1.
    nxt=obs.clone()
    nxt[:,1,9]=0.
    batch=dict(observation=obs,next_observation=nxt,state=obs.reshape(8,-1),
               next_state=nxt.reshape(8,-1),continuous=torch.randn(8,2,2).clamp(-1.,1.),
               reward=torch.randn(8),terminated=torch.zeros(8))
    actor_before=[p.detach().clone() for p in learner.actors[0].parameters()]
    tgt_before=[p.detach().clone() for p in learner.target_actors[0].parameters()]
    m1=learner.update(batch)
    assert learner.updates==1
    assert "critic_loss" in m1 and "actor_loss" not in m1
    for a,b in zip(actor_before,learner.actors[0].parameters()):
        assert torch.equal(a,b)
    m2=learner.update(batch)
    assert learner.updates==2 and "actor_loss" in m2
    assert torch.isfinite(torch.tensor([m2["critic_loss"],m2["actor_loss"]])).all()
    assert any(not torch.equal(a,b) for a,b in zip(actor_before,learner.actors[0].parameters()))
    assert any(not torch.equal(a,b) for a,b in zip(tgt_before,learner.target_actors[0].parameters()))
    for old,cur,target in zip(tgt_before,learner.actors[0].parameters(),
                              learner.target_actors[0].parameters()):
        assert torch.allclose(target,old*(1.-learner.tau)+cur.detach()*learner.tau,atol=1e-6)
