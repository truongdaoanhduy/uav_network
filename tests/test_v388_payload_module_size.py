from pathlib import Path

def test_injection_and_extracted_payload_modules_fit_500_lines():
    k=Path(__file__).resolve().parents[1]/'research/zhang_xue/src/zhang_xue/gpu/kernels'
    paths=[k/'inject_v67.py',*k.glob('inject_*v388.py')]
    for p in paths:assert len(p.read_text().splitlines())<=500,p
