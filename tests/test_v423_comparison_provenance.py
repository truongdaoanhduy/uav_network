"""A changed child source/runtime invalidates an otherwise paired comparison."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize("field", ["source_digest", "script_sha256", "runtime"])
def test_comparison_refuses_child_source_or_runtime_drift(monkeypatch, tmp_path, field):
    from scripts.experiments import v423_cpu_compare as study
    calls = []
    def child(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        row = dict(config=asdict(study.CPUConfig()), algo="matd3",
                   identity={"initial": "paired"}, case_identity={"seeds": [1]},
                   source_digest="stable", script_sha256="stable",
                   runtime={"torch": "stable"})
        if calls:
            row[field] = {"torch": "changed"} if field == "runtime" else "changed"
        calls.append(output)
        (output / "RESULT.json").write_text(json.dumps(row))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(study.subprocess, "run", child)
    with pytest.raises(RuntimeError, match="source|runtime|provenance"):
        study.main(["--output", str(tmp_path / "comparison")])
