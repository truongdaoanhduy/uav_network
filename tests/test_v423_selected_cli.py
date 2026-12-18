"""The selected CPU entrypoint must dispatch BN + fixed MAC without silent scaling."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def test_selected_cpu_plan_uses_fixed_mac_and_batchnorm():
    result=subprocess.run([sys.executable,str(ROOT/"scripts/run_selected_baseline.py"),
        "train","--algo","masac","--outer-steps","20","--checkpoint-dir","/tmp/v423-plan",
        "--device","cpu","--cpu-diagnostic","--dry-run"],text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    plan=json.loads(result.stdout)
    assert plan["baseline"]["hidden_norm"]=="batchnorm"
    assert plan["baseline"]["network_rule"]=="v422_no_route"
    assert plan["baseline"]["pre_tanh_reg"]==0
    assert plan["cpu_budget"]["num_envs"]==4
    assert plan["cpu_budget"]["outer_steps"]==20
    cmd=plan["command"]
    assert cmd[cmd.index("--norm")+1]=="batchnorm"
    assert cmd[cmd.index("--network")+1]=="v422"


def test_selected_cli_blocks_unverified_cuda_path_instead_of_old_unmodified_model():
    result=subprocess.run([sys.executable,str(ROOT/"scripts/run_selected_baseline.py"),
        "train","--algo","matd3","--outer-steps","20","--checkpoint-dir","/tmp/v423-plan",
        "--device","cuda:0","--dry-run"],text=True,capture_output=True)
    assert result.returncode==2
    assert "CPU" in result.stderr
