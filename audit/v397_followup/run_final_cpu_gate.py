"""Re-run the prior maintained CPU gate and every new V397 audit contract."""
from pathlib import Path
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).resolve().parent / "evidence"


def main():
    selected = []
    for case in ET.parse(EVIDENCE / "FINAL_CPU_GATE.xml").iter("testcase"):
        parts = case.attrib["classname"].split(".")
        for cut in range(len(parts), 0, -1):
            path = Path(*parts[:cut]).with_suffix(".py")
            if (ROOT / path).is_file():
                break
        else:
            raise RuntimeError(case.attrib)
        selected.append("::".join([path.as_posix(), *parts[cut:], case.attrib["name"]]))
    selected = list(dict.fromkeys(selected))
    selected += [
        "tests/test_v397_actor_batch_norm_trial.py",
        "tests/test_v397_ds_caller_precision.py",
        "tests/test_v363_zhang_max_sum_audit.py",
        "tests/test_v374_power_comparison.py",
        "tests/test_v372_six_way_power_flight.py",
        "tests/test_v89_static_packet_semantics.py",
    ]
    command = [sys.executable, "-m", "pytest", "-q", "--tb=short", *selected,
               f"--junitxml={EVIDENCE / 'FINAL_CPU_GATE_V397.xml'}"]
    log = EVIDENCE / "FINAL_CPU_GATE_V397.log"
    if log.exists():
        raise FileExistsError(log)
    start = time.time()
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=900)
    receipt = {"scope": "maintained CPU regression gate, not the full historical suite",
               "command": command, "exit_code": result.returncode,
               "wall_s": time.time() - start}
    (EVIDENCE / "FINAL_CPU_GATE_V397_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2) + "\n")
    print("\n".join(log.read_text().splitlines()[-15:]), flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
