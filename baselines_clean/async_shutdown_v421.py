"""Bounded teardown for our spawned asynchronous evaluator and its queues."""
import queue
import time


def shutdown_async_evaluator_v421(inputs,outputs,process,*,timeout_s=60.,force_join_s=5.):
    if timeout_s<0 or force_join_s<=0:raise ValueError('Invalid evaluator shutdown timeout')
    deadline=time.monotonic()+timeout_s
    records=[];sent=False;status='graceful'
    def drain():
        if outputs is None:return
        while True:
            try:records.append(outputs.get_nowait())
            except queue.Empty:return
    try:
        while process.is_alive() and time.monotonic()<deadline:
            remaining=max(0.,deadline-time.monotonic())
            if not sent:
                try:inputs.put(None,timeout=min(.05,remaining));sent=True
                except queue.Full:pass
            drain()
            process.join(timeout=min(.05,max(0.,deadline-time.monotonic())))
        if not process.is_alive():
            process.join(timeout=0)
            drain()
            if process.exitcode!=0:status='failed'
    finally:
        if process.is_alive():
            status='terminated';process.terminate();process.join(timeout=force_join_s)
            if process.is_alive():
                status='killed';process.kill();process.join(timeout=force_join_s)
            if process.is_alive():raise RuntimeError('Evaluator survived terminate and kill')
        # Do not wait on queue feeder threads whose peer has been cancelled.
        # Never read a queue after terminating a writer midway through a frame.
        for channel in (inputs,outputs):
            if channel is not None:channel.cancel_join_thread();channel.close()
    return dict(status=status,exit_code=process.exitcode,sentinel_sent=sent,results=records)
