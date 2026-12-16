"""Installation preflight for the active V420 runtime; no GPU execution claim."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]


def main():
    from scripts.maintenance.verify_scenario_lock_v420 import check_lock
    from scripts.gpu.v395_active_config_contract import load_v395_neighbor82_contract
    errors=check_lock(ROOT,ROOT/'research/zhang_xue/SCENARIO_LOCK_V420.json')
    if errors:raise RuntimeError('V420 scenario verification failed: '+repr(errors))
    science=load_v395_neighbor82_contract()['scientific']
    expected={'num_targets':15,'num_buildings':10,'num_blackouts':3,
              'uav_alt_m':100.,'ds_aoi_eta':0.,'source_dynamic_phy_v330':False}
    for key,value in expected.items():
        if science[key]!=value:raise ValueError('Active baseline mismatch: '+key)
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
    for algorithm in (CanonicalMATD3FP32,CanonicalMASACFP32):
        model=algorithm(num_agents=6,obs_dim=91,cont_dim=5,disc_dim=8,
                        device='cpu',xy_geometry='radial_disk',tau=.01)
        assert model.obs_dim==91 and model.cont_dim==5 and model.disc_dim==8
    print('V420 current baseline: PASS | MATD3/MASAC obs=91 action=5+8 seed=44 '
          'targets=15 buildings=10 blackouts=3 altitude=100m (CPU import/config check)')
    return 0


if __name__=='__main__':raise SystemExit(main())
