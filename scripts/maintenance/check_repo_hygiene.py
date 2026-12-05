#!/usr/bin/env python3
"""Audit legacy clutter and fail closed on NEW generated artifacts/root clutter.

Historical evidence is reported as debt, never silently deleted. The --base
gate intentionally checks only additions; old Git content remains reproducible.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
GENERATED = {
    ".jsonl", ".log", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".zip", ".svg", ".mp4",
    ".csv", ".ipynb", ".pt", ".pth", ".ckpt", ".npy", ".npz",
    ".parquet", ".h5", ".hdf5", ".pkl", ".pickle",
}
BLOCKED_PARTS = {
    "outputs", "wandb", ".venv", "node_modules", "build", "dist",
    "__pycache__", ".pytest_cache", ".ruff_cache",
}
ROOT_ALLOWED = {
    "AGENTS.md", "README.md", "setup.sh", "pyproject.toml",
    ".gitignore", ".editorconfig", "LICENSE", "LICENSE.md", "CITATION.cff",
    "SOURCE_SHA256_MANIFEST.json",
    "requirements.txt", "requirements-vast.txt", "requirements-sandbox.txt",
    "requirements-tracking.txt", "requirements-plots.txt",
}


def path_issues(path: str) -> list[str]:
    """Only policy for *new* files; legacy files are inventoried separately."""
    p = Path(path)
    issues: list[str] = []
    if any(part in BLOCKED_PARTS or part.endswith(".egg-info") for part in p.parts):
        issues.append("generated directory must stay outside tracked Git")
    if p.suffix.lower() in GENERATED:
        issues.append("generated binary/log/plot must stay outside tracked Git")
    if (p.suffix.lower() == ".json" and p.parts[0] in
            {"docs", "audits", "reports", "legacy_evidence"}):
        issues.append("new experiment JSON evidence belongs outside source Git")
    if len(p.parts) == 1 and p.name not in ROOT_ALLOWED:
        issues.append("unexpected root file; use a named folder or update owner contract")
    return issues


def audit_inventory(paths: list[str]) -> dict:
    counts = Counter(Path(s).suffix.lower() for s in paths
                     if Path(s).suffix.lower() in GENERATED)
    return {
        "tracked_files": len(paths),
        "historical_generated_artifacts": sum(counts.values()),
        "generated_artifacts_by_extension": dict(sorted(counts.items())),
        "root_legacy_documents": sorted(s for s in paths
                                        if "/" not in s and s not in ROOT_ALLOWED),
    }


def git(*args: str) -> list[str]:
    run = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                         text=True, check=True)
    return [s for s in run.stdout.splitlines() if s]


def newly_added(base: str) -> list[str]:
    tracked = git("diff", "--name-only", "--diff-filter=AR", base, "HEAD")
    staged = git("diff", "--cached", "--name-only", "--diff-filter=AR")
    untracked = git("ls-files", "--others", "--exclude-standard")
    return sorted(set(tracked + staged + untracked))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--audit", action="store_true", help="Inventory historical Git debt; no deletion")
    p.add_argument("--enforce-new", action="store_true",
                   help="Reject newly added output artifacts and root clutter")
    p.add_argument("--base", help="Immutable SHA or ref for --enforce-new")
    args = p.parse_args()
    if not args.audit and not args.enforce_new:
        p.error("Select --audit, --enforce-new, or both")
    if args.enforce_new and not args.base:
        p.error("--enforce-new requires --base")
    try:
        if args.audit:
            summary = audit_inventory(git("ls-files"))
            print(f"HISTORICAL_DEBT tracked={summary['tracked_files']} "
                  f"generated={summary['historical_generated_artifacts']} "
                  f"root_legacy={len(summary['root_legacy_documents'])}")
            for name, count in summary["generated_artifacts_by_extension"].items():
                print(f"  {name}={count}")
            for name in summary["root_legacy_documents"]:
                print(f"  root_legacy: {name}")
        if args.enforce_new:
            names = newly_added(args.base)
            failures = {name: items for name in names
                        if (items := path_issues(name))}
            print(f"NEW_HYGIENE {'FAIL' if failures else 'PASS'} "
                  f"examined={len(names)} violations={len(failures)}")
            for name, issues in failures.items():
                print(f"  {name}: {'; '.join(issues)}")
            return 2 if failures else 0
    except subprocess.CalledProcessError as exc:
        p.error(f"git failed: {exc.stderr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
