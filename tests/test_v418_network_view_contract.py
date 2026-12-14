"""Confirmed Warp reference ABI hazard stays eliminated across device helpers."""
import ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GPU=ROOT/"research/zhang_xue/src/zhang_xue/gpu"

def test_no_full_network_struct_reference_in_device_source():
    for p in GPU.rglob("*.py"):
        tree=ast.parse(p.read_text())
        for n in ast.walk(tree):
            if isinstance(n,ast.Subscript) and ast.unparse(n.value)=="wp.ref":
                assert ast.unparse(n.slice)!="NetworkBuffersV67",str(p)

def test_v418_views_are_bounded_array_only_descriptors():
    modules=list(GPU.glob("network_view_v418_*.py"))
    assert len(modules)==16
    classes=0
    for p in modules:
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n,ast.ClassDef):
                fields=[f for f in n.body if isinstance(f,ast.AnnAssign)]
                assert 1<=len(fields)<=18,(p,n.name)
                assert all(isinstance(f.annotation,ast.Call) and
                           ast.unparse(f.annotation.func).startswith("wp.array")
                           for f in fields),(p,n.name)
                classes+=1
    assert classes>=40
