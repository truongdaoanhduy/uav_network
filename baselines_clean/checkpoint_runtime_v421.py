"""Numerical dependency versions are part of the exact-resume contract."""
import platform
import numpy as np
import torch

def runtime_versions_v421(env):
    warp_version=None
    if hasattr(env,'world'):
        import warp
        warp_version=str(warp.__version__)
    return dict(schema='V421_RUNTIME_VERSIONS_1',python=platform.python_version(),
                numpy=str(np.__version__),torch=str(torch.__version__),warp=warp_version)

def validate_runtime_versions_v421(saved,env):
    expected=runtime_versions_v421(env)
    if saved!=expected:
        wrong=sorted(k for k in expected if not isinstance(saved,dict) or saved.get(k)!=expected[k])
        raise ValueError('Resume runtime version mismatch/missing: '+', '.join(wrong))
