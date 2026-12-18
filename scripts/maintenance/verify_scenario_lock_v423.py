"""V423 selected BN+MAC runtime lock; V422/V421/V420 ancestry stays immutable."""
import argparse,hashlib,json
from pathlib import Path
try:
    from scripts.maintenance.verify_scenario_lock_v422 import check as check_v422
    from scripts.maintenance.verify_scenario_lock_v417 import safe_path
except ModuleNotFoundError:
    from verify_scenario_lock_v422 import check as check_v422
    from verify_scenario_lock_v417 import safe_path

ROOT=Path(__file__).resolve().parents[2]
PARENT="configs/experiments/v422_no_route_lock.json"
PARENT_SHA256="ee518a2ad735a2a5000402389b4012ae726987c14378a9f62e3291fd5bdb6896"
LOCK="configs/baselines/v423_runtime_lock.json"
FILES=("baselines_clean/checkpoint_v423.py","baselines_clean/hidden_norm_v421.py","baselines_clean/matd3_hidden_norm_v421.py",
       "scripts/presets/selected_v421.py",
       "baselines_clean/models_v423.py","baselines_clean/masac_batchnorm_v423.py",
       "baselines_clean/runtime_v423.py","scripts/experiments/v423_cpu_compare.py",
       "scripts/presets/selected_v423.py","scripts/run_selected_baseline.py",
       "configs/baselines/selected_v423.yaml","configs/diagnostics/v423_cpu_comparison.yaml",
       "scripts/maintenance/verify_scenario_lock_v423.py")


def check(root=ROOT):
    root=Path(root).resolve()
    errors=list(check_v422(root))
    try:data=json.loads((root/LOCK).read_text())
    except (OSError,ValueError):return errors+["Missing/invalid V423 runtime lock"]
    if data.get("schema")!="V423_SELECTED_RUNTIME_LOCK_1":
        errors.append("V423 schema mismatch")
    if data.get("parent")!={"path":PARENT,"sha256":PARENT_SHA256}:
        errors.append("V423 parent identity changed")
    if hashlib.sha256((root/PARENT).read_bytes()).hexdigest()!=PARENT_SHA256:
        errors.append("V422 parent bytes changed")
    if data.get("selected")!={"hidden_norm":"batchnorm","network_rule":"v422_no_route",
                              "contact_rule":"v421_closed","pre_tanh_reg":0.}:
        errors.append("V423 selected contract changed")
    if set(data.get("files",{}))!=set(FILES):errors.append("V423 source inventory changed")
    for name,sha in data.get("files",{}).items():
        path=safe_path(root,name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            errors.append("V423 source changed: "+name)
    return sorted(errors)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--check",required=True,action="store_true")
    p.add_argument("--root",type=Path,default=ROOT);args=p.parse_args()
    errors=check(args.root)
    for e in errors:print("FAIL "+e)
    if not errors:print("PASS V423 BN+MAC runtime; V422/V421/V420 ancestry unchanged")
    return bool(errors)


if __name__=="__main__":raise SystemExit(main())
