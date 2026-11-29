#!/usr/bin/env python3
"""Generate opt-in 3-action XY+power-only learners from frozen 2D canonical source.
No modification of the canonical originals. Strict anchors prevent silent source drift.
"""
from pathlib import Path
import hashlib,sys
ROOT=Path(__file__).resolve().parents[2]
src=ROOT/"uav_network/algorithms/baselines/canonical_continuous.py"
dst=ROOT/"uav_network/algorithms/baselines/v152_canonical_power.py"
content=src.read_text()
def change(old,new):
    global content
    if content.count(old)!=1:
        raise RuntimeError(f"anchor mismatch: {old!r}: {content.count(old)}")
    content=content.replace(old,new,1)
change('if config.continuous_dim != 2 or config.network.power_control != "fixed":',
       'if config.continuous_dim != 3 or config.network.power_control != "learned":')
change("""raise ValueError("Canonical continuous baseline requires power_control='fixed' and continuous_dim=2")""",
       """raise ValueError("V152 power-only requires power_control='learned' and continuous_dim=3")""")
assert content.count('self.act_dim = 2') == 2
content = content.replace('self.act_dim = 2', 'self.act_dim = 3')
change('v87_canonical_continuous_matd3','v152_canonical_power_matd3')
change('v87_canonical_continuous_masac','v152_canonical_power_masac')
change('targeting -dim(A_i) = -2.0.','targeting -dim(A_i) = -3.0.')
change('"""Textbook CTDE MASAC (Haarnoja ICML 2018 / 2019 SAC v2) for 2D continuous UAV motion."""',
       '"""Experimental CTDE MASAC with continuous XY + learned RF power. Rule-based communication."""')
# Deliberately reuse existing neural loss/updates, act dimensionality now 3, and
# event-driven rule-based destination. Does not learn extra discrete scheduling.
if dst.exists():
    if dst.read_text()!=content:raise RuntimeError("Refuse overwrite modified V152 module")
else:dst.write_text(content)
compile(content,str(dst),"exec")
print("V152_POWER_MODULE",dst,"SRC_SHA256",hashlib.sha256(src.read_bytes()).hexdigest(),
      "GENERATED_SHA256",hashlib.sha256(content.encode()).hexdigest())
