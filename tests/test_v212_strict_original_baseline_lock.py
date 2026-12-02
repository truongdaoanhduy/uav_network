"""V212 audit locks existing ORIGINAL continuous baseline config and launcher only.

No change to algorithms, losses, observation, reward, or scenario.
"""
import hashlib
from pathlib import Path
import yaml

from scripts.gpu.v211_gpu_preprocessing_probe import plan_command

ROOT = Path(__file__).resolve().parents[1]
CORE_SHA = "b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"
SCENARIO_SHA = "8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"


def test_v212_source_and_world_byte_identical_to_original():
    paths = {
        "uav_network/algorithms/baselines/canonical_continuous.py": CORE_SHA,
        "research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml": SCENARIO_SHA,
    }
    for path, expected in paths.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected


def test_v212_textbook_lr_and_delay_without_experimental_modifications():
    cfg = yaml.safe_load((ROOT / "configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml").read_text())
    assert cfg["runtime"]["amp_mode"] == "off"
    for name in ("matd3", "masac"):
        h = cfg[name]
        assert h["learning_rate"] == 3e-4
        assert h["activation"] == "relu"
        assert h["hidden_sizes"] == [256, 256]
        for key in ("actor_layer_norm", "critic_layer_norm", "actor_batch_norm", "critic_batch_norm"):
            assert h[key] is False
        assert h["critic_huber_delta"] == 0.0
        assert h["grad_clip_norm"] == 0.0
    assert cfg["matd3"]["policy_delay"] == 2
    assert cfg["matd3"]["pre_tanh_reg"] == 0.0
    assert cfg["matd3"]["actor_output_regularization"] == 0.0
    assert cfg["matd3"]["target_noise_std"] == 0.2
    assert cfg["matd3"]["target_noise_clip"] == 0.5
    assert cfg["matd3"]["exploration_noise_std"] == 0.1
    assert "policy_delay" not in cfg["masac"]


def test_v212_actual_matd3_command_is_fp32_raw_and_original_delay(tmp_path):
    cmd, hp = plan_command(
        algorithm="matd3", mode="raw", actor_lr=3e-4, policy_delay=2,
        warmup_transitions=131072, steps=240, output_dir=tmp_path / "matd3"
    )
    assert hp["actor_lr"] == hp["critic_lr"] == 3e-4
    assert hp["policy_delay"] == 2
    assert hp["observation_transform"] == "raw"
    assert hp["warmup_transitions"] == 131072
    for flag, val in {
        "--baseline-mode": "canonical_continuous",
        "--replay-action-mode": "raw",
        "--replay-backend": "cuda_compact_fp32",
        "--fp32-matmul-precision": "highest",
        "--v211-observation-transform": "raw",
        "--learning-starts": "131072",
        "--lr-schedule": "constant",
    }.items():
        assert cmd[cmd.index(flag) + 1] == val
    for forbidden in ("--amp-fp16", "--amp-bf16", "--v210-proposed-pre-tanh-reg",
                      "--v149-per-agent-alpha", "--v147-inactive-agent-mask"):
        assert forbidden not in cmd


def test_v212_actual_masac_command_is_fp32_raw_without_delayed_actor(tmp_path):
    cmd, hp = plan_command(
        algorithm="masac", mode="raw", actor_lr=3e-4,
        steps=240, output_dir=tmp_path / "masac"
    )
    assert hp["actor_lr"] == hp["critic_lr"] == 3e-4
    assert hp["policy_delay"] is None
    assert hp["observation_transform"] == "raw"
    assert cmd[cmd.index("--baseline-mode") + 1] == "canonical_continuous"
    assert cmd[cmd.index("--replay-backend") + 1] == "cuda_compact_fp32"
    assert cmd[cmd.index("--fp32-matmul-precision") + 1] == "highest"
    assert cmd[cmd.index("--v211-observation-transform") + 1] == "raw"
    assert "--v210-proposed-pre-tanh-reg" not in cmd
