from pathlib import Path

def test_v383_edited_large_modules_are_split_under_repository_500_line_limit():
    root=Path(__file__).resolve().parents[1]
    paths=['scripts/gpu/train_one_hop_power_v365.py',
        'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
        'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
    for rel in paths:
        assert len((root/rel).read_text().splitlines())<=500,rel
