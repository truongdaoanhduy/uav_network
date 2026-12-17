"""Recover only unreadable cached bytes; semantic verification still fails closed."""
import json
import tempfile
import warnings
from pathlib import Path

def reusable_worker_cache(path,request,verify_worker):
    path=Path(path)
    try:
        payload=json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError,UnicodeDecodeError) as error:
        # Reserve a unique destination in the same directory, then rename the
        # original bytes atomically. No malformed cache is silently deleted.
        import os
        fd,name=tempfile.mkstemp(prefix=path.name+'.corrupt-',dir=path.parent)
        os.close(fd)
        quarantine=Path(name)
        try:
            path.replace(quarantine)
        except BaseException:
            quarantine.unlink(missing_ok=True)
            raise
        warnings.warn('Unreadable evaluation cache quarantined at '+str(quarantine)+
                      ' ('+type(error).__name__+'); recomputing this worker.',
                      RuntimeWarning,stacklevel=2)
        return False
    # Valid JSON with wrong identity/schema is evidence of a contract mismatch.
    # Keep that failure visible instead of treating it as disposable corruption.
    verify_worker(payload,request)
    return True
