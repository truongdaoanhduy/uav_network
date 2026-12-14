"""V411 P1 D5: verify migrated sub-struct ABI, verifying that the remaining ref sites have been removed."""
import ctypes
import importlib
from pathlib import Path

from zhang_xue.gpu.state_v67 import NetworkBuffersV67


def test_monolithic_struct_size_and_zero_remaining_ref_sites():
    assert ctypes.sizeof(NetworkBuffersV67.ctype)==10416
    kernels=Path(__file__).resolve().parents[1]/"research/zhang_xue/src/zhang_xue/gpu/kernels"
    sites=sum(p.read_text().count("wp.ref[NetworkBuffersV67]") for p in kernels.glob("*.py"))
    assert sites==0, f"Unsafe monolithic ref sites remain: {sites}"


def test_all_narrow_view_structs_have_at_most_840_bytes():
    gpu_dir=Path(__file__).resolve().parents[1]/"research/zhang_xue/src/zhang_xue/gpu"
    modules=sorted(gpu_dir.glob("network_view_v411_*.py"))
    assert len(modules)==11, len(modules)
    total=0
    for p in modules:
        mod=importlib.import_module("zhang_xue.gpu."+p.stem)
        for name in dir(mod):
            obj=getattr(mod,name)
            if name.startswith("NV411_") and hasattr(obj,"ctype"):
                assert 0 < ctypes.sizeof(obj.ctype) <= 840,(p.name,name,ctypes.sizeof(obj.ctype))
                total+=1
    assert total>=11
