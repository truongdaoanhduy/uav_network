"""Use real child processes and bounded queues to exercise shutdown, not mocks."""
import multiprocessing as mp
import time
import pytest


def responsive(inputs,outputs,ready):
    ready.set()
    while True:
        item=inputs.get()
        if item is None:return
        outputs.put({'step':item})


def blocked(inputs,outputs,ready):
    ready.set()
    time.sleep(60)


def ignores_term(inputs,outputs,ready):
    import signal
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    ready.set()
    time.sleep(60)


@pytest.mark.parametrize('kind',['responsive','blocked','ignores_term'])
def test_shutdown_handles_live_full_and_sigterm_ignoring_children(kind):
    from baselines_clean.async_shutdown_v421 import shutdown_async_evaluator_v421
    import os
    if kind=='ignores_term' and os.name!='posix':pytest.skip('POSIX signals required')
    ctx=mp.get_context('spawn');inputs=ctx.Queue(maxsize=1);outputs=ctx.Queue(maxsize=2)
    ready=ctx.Event();target=globals()[kind]
    proc=ctx.Process(target=target,args=(inputs,outputs,ready));proc.start()
    try:
        assert ready.wait(10)
        inputs.put(7,timeout=1)
        start=time.monotonic()
        result=shutdown_async_evaluator_v421(inputs,outputs,proc,timeout_s=.4,force_join_s=.3)
        assert time.monotonic()-start<3
        assert not proc.is_alive()
        assert result['status']=={'responsive':'graceful','blocked':'terminated','ignores_term':'killed'}[kind]
        if kind=='responsive':assert result['results']==[{'step':7}]
    finally:
        if proc.is_alive():proc.kill();proc.join(2)
        for q in (inputs,outputs):q.cancel_join_thread();q.close()


def test_async_best_actor_cannot_overwrite_inline_learner_checkpoint(tmp_path):
    import torch
    from baselines_clean.async_best_policy_v420 import AsyncBestPolicy
    inline=tmp_path/'matd3_seed44_best_policy.pt'
    original=b'inline learner and optimizer checkpoint'
    inline.write_bytes(original)
    best=AsyncBestPolicy(dict(checkpoint_dir=str(tmp_path),algo='matd3',seed=44))
    assert best.capture(dict(eval_return_mean=7.,train_outer_step=8),{'weight':torch.ones(1)})
    assert inline.read_bytes()==original
    actor=torch.load(tmp_path/'matd3_seed44_best_async_actor.pt',weights_only=True)
    assert actor['policy_only'] and actor['train_outer_step']==8
