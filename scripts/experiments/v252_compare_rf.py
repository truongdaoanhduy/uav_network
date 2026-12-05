"""Run matched V252 SAR profiles with the full-tick battery guard."""
import yaml

from scripts.experiments.v251_compare_rf import CONFIG_DIR, main

PROFILES = {
    "legacy12": CONFIG_DIR / "scenario_v252_energy220k_h1200_h100_legacy12.yaml",
    "rooftop": CONFIG_DIR / "scenario_v252_energy220k_h1200_h100_rooftop.yaml",
}

if __name__ == "__main__":
    for profile in PROFILES.values():
        if yaml.safe_load(profile.read_text()).get("energy_full_step_preflight") is not True:
            raise ValueError(f"Missing full-step battery guard: {profile.name}")
    main(profiles=PROFILES, expected=(100, 110, .90, .10, 1200))
