"""Experimental diagnostic only: compile generated CPU functions without AVX.

Keeps production sources and the installed Warp wheel untouched. Use a dedicated
cache because Warp's own source hash does not include this compiler-input wrapper.
This is not enabled by the training runner or accepted as a production fix.
"""
import hashlib
import inspect
import json
from pathlib import Path
import warp as wp
from warp._src import build

def install_cpu_target_guard():
    wp.config.cpu_compiler_flags = ""
    original = build.build_cpu
    prefix = '#pragma clang attribute push(__attribute__((target("no-avx,no-avx2,no-f16c,no-fma"))), apply_to=function)\n'
    suffix = '\n#pragma clang attribute pop\n'
    def guarded_build(*args, **kwargs):
        bound = inspect.signature(original).bind(*args, **kwargs)
        source = Path(bound.arguments["cpp_path"])
        modified = source.with_suffix(".no_avx.cpp")
        modified.write_text(prefix + source.read_text() + suffix)
        bound.arguments["cpp_path"] = str(modified)
        bound.arguments["use_precompiled_headers"] = False
        print("CPU_TARGET_GUARD", json.dumps({
            "source": str(source), "modified_source": str(modified),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "modified_sha256": hashlib.sha256(modified.read_bytes()).hexdigest(),
            "object": str(bound.arguments["obj_path"]),
        }), flush=True)
        return original(*bound.args, **bound.kwargs)
    build.build_cpu = guarded_build
