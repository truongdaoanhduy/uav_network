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
