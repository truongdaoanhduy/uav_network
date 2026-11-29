"""V160 mandatory proof tests; deliberately fail against V158 prior to fix."""
from __future__ import annotations
import ast,math,re,subprocess,sys,json
from pathlib import Path
import pytest

SRC=Path(__file__).resolve().parents[1]
YAML=SRC/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"

def plan(algorithm:str,tmp_path):
    proc=subprocess.run([sys.executable,str(SRC/"scripts/gpu/v157_launch.py"),
        "--algorithm",algorithm,"--steps","1000","--episodes","2",
        "--offline-ok","--runs-dir",str(tmp_path/algorithm)],
        capture_output=True,text=True,timeout=30,cwd=SRC)
    assert proc.returncode==0,proc.stderr
    return json.loads(proc.stdout)

def test_v160_p0_1_matd3_mask_default_while_masac_mask(tmp_path):
    mat=plan("matd3",tmp_path)["training_command"]
    sac=plan("masac",tmp_path)["training_command"]
    assert "--v147-inactive-agent-mask" in mat,mat
    assert "--v149-per-agent-alpha" in sac,sac
    assert "--v149-per-agent-alpha" not in mat
    assert "--v147-inactive-agent-mask" not in sac

def test_v160_p0_2_torch_warp_step_and_reset_same_cuda_stream():
    text=(SRC/"scripts/gpu/run_v151_episode_rollout.py").read_text()
    assert text.count("with wp.ScopedStream(_wp_stream):")==2
    assert "wp.stream_from_torch(torch.cuda.current_stream(act_cont.device))" in text
    assert text.index("with wp.ScopedStream(_wp_stream):") < text.index("world.step(wp.from_torch")

def test_v160_p0_3_cpu_deng_theoretical_max_consistent():
    from zhang_xue.belief.dempster_shafer import DENG_THEORETICAL_MAX_BITS,deng_entropy
    assert math.isclose(deng_entropy(.2,.2,.6)/DENG_THEORETICAL_MAX_BITS,1.,rel_tol=1e-14)
    src=(SRC/"research/zhang_xue/src/zhang_xue/environment/transition.py").read_text()
    dest=(SRC/"research/zhang_xue/src/zhang_xue/communication/delivery.py").read_text()
    assert "u_now = deng_entropy(m_t_team, m_f_team, u_ds) / DENG_THEORETICAL_MAX_BITS" in src
    assert "h_post) / DENG_THEORETICAL_MAX_BITS" in dest

def test_v160_p0_3_deng_reset_without_phantom_reward_first_visit_unchanged():
    cpu=(SRC/"research/zhang_xue/src/zhang_xue/environment/core.py").read_text()
    gpu=(SRC/"research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py").read_text()
    assert "DENG_THEORETICAL_MAX_BITS" in cpu or "math.log2(5.0)" in cpu
    assert "u_prev_init" in gpu
    assert "u_prev_init" in (SRC/"research/zhang_xue/src/zhang_xue/gpu/mission_v79.py").read_text()

def test_v160_frozen_yaml_and_canonical_unchanged():
    from hashlib import sha256
    assert sha256(YAML.read_bytes()).hexdigest()=="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"
    assert sha256((SRC/"uav_network/algorithms/baselines/canonical_continuous.py").read_bytes()).hexdigest()=="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"

def test_v160_cpu_deng_reset_expected_mass():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from dataclasses import replace
    cfg=replace(load_scenario(YAML),exploration_reward_mode="deng_entropy")
    env=ZhangXue7NodePacketEnv(cfg);env.reset(seed=44)
    expected=math.log(3)/math.log(5)
    assert abs(float(env.team_u_prev[0])-expected)<1e-10

def test_v160_legal_cells_exactly_392():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    cfg=load_scenario(YAML);env=ZhangXue7NodePacketEnv(cfg)
    legal=[j for j in range(400) if all((((j%20+.5)*50-bx)**2+((j//20+.5)*50-by)**2)>r*r for bx,by,r,h in env.buildings)]
    assert len(legal)==392
