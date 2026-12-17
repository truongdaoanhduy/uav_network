"""Failed evaluation workers must not leave their child processes running."""
import os
from pathlib import Path
import signal
import sys
import time

import pytest

from scripts.eval_pool8100.coordinator import run_concurrent


@pytest.mark.skipif(os.name != 'posix', reason='POSIX process groups required')
@pytest.mark.parametrize('ignore_term', [False, True])
def test_failed_worker_cancels_its_descendants(tmp_path, ignore_term):
    ready = tmp_path / 'child.pid'
    child = ('import os,pathlib,sys,time;'
             'pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)')
    if ignore_term:
        child = 'import signal;signal.signal(signal.SIGTERM,signal.SIG_IGN);' + child
    parent = ('import subprocess,sys,time,pathlib;'
              'subprocess.Popen([sys.executable,"-c",sys.argv[1],sys.argv[2]]);'
              'end=time.monotonic()+5\n'
              'while not pathlib.Path(sys.argv[2]).exists():\n'
              ' if time.monotonic()>end:sys.exit(8)\n'
              ' time.sleep(.01)\n'
              'sys.exit(7)')
    pid = None
    try:
        with pytest.raises(RuntimeError, match='worker failed'):
            run_concurrent([([sys.executable, '-c', parent, child, str(ready)], tmp_path / 'worker.log')])
        pid = int(ready.read_text())
        def live():
            status = Path(f'/proc/{pid}/stat')
            return status.exists() and status.read_text().split(') ', 1)[1][0] != 'Z'
        end = time.monotonic() + 2
        while live() and time.monotonic() < end:
            time.sleep(.01)
        assert not live(), 'worker exited but its child is still executing'
    finally:
        if pid is None and ready.exists():pid = int(ready.read_text())
        if pid is not None:
            try:os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:pass


def test_explicit_worker_caches_are_reused_across_waves(tmp_path):
    caches = [tmp_path / 'kernel_cache' / 'gpu0_source1',
              tmp_path / 'kernel_cache' / 'gpu1_source1']
    code = 'import os;print(os.environ["WARP_CACHE_PATH"])'
    first = [tmp_path / 'wave0_gpu0.log', tmp_path / 'wave0_gpu1.log']
    run_concurrent([([sys.executable, '-c', code], p) for p in first], cache_paths=caches)
    second = tmp_path / 'wave1_gpu0.log'
    run_concurrent([([sys.executable, '-c', code], second)], cache_paths=[caches[0]])
    assert first[0].read_text() == second.read_text() == str(caches[0]) + '\n'
    assert first[1].read_text() == str(caches[1]) + '\n'
    assert caches[0] != caches[1]
