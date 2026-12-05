"""Run matched V254 20-building 40-target SAR profiles with the full-tick battery guard."""
import yaml

from scripts.experiments.v251_compare_rf import CONFIG_DIR, main

PROFILES = {
    "legacy12": CONFIG_DIR / "scenario_v254_energy220k_h1200_h100_b20_t40_legacy12.yaml",
    "rooftop": CONFIG_DIR / "scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml",
}

if __name__ == "__main__":
    for profile in PROFILES.values():
        config = yaml.safe_load(profile.read_text())
        if config.get("num_buildings") != 20 or config.get("num_targets") != 40:
            raise ValueError(f"V254 requires exactly 20 buildings and 40 targets: {profile.name}")
        if config.get("energy_full_step_preflight") is not True:
            raise ValueError(f"Missing full-step battery guard: {profile.name}")
    main(profiles=PROFILES, expected=(100, 110, .90, .10, 1200))
