"""A repeated CLI output path must not destroy the prior experiment evidence."""
import sys
import pytest
from audit.v397_followup import measure_batch_norm_v397, measure_causal_v397


@pytest.mark.parametrize('module', [measure_batch_norm_v397, measure_causal_v397])
def test_existing_report_is_rejected_before_entering_training(module, tmp_path, monkeypatch):
    output = tmp_path / 'measured.json'
    sentinel = b'{"original_evidence": 397}\n'
    output.write_bytes(sentinel)
    calls = []

    def simulated_training():
        calls.append('training_entered')
        output.write_text('{}')

    monkeypatch.setattr(sys, 'argv', [module.__file__, '--out', str(output)])
    monkeypatch.setattr(module.probe, 'main', simulated_training)
    with pytest.raises(FileExistsError):
        module.main()
    assert calls == []
    assert output.read_bytes() == sentinel
