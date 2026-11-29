"""CPU coverage evidence: legal target placement vs full map, team vs actual GCS deliveries."""
from __future__ import annotations
import numpy as np


def observed_coverage_stats(ledger_gen_ts_s, gcs_latest_u_s, actor_diag, legal_ids):
    """Report physically legal target-cell area without oracle discovery/confirmation."""
    own_seen = np.any(ledger_gen_ts_s[actor_diag, actor_diag, :] >= 0, axis=0)
    legal = np.asarray(legal_ids, dtype=np.intp)
    if legal.ndim != 1 or legal.size == 0:
        raise ValueError("Legal target cells cannot be empty")
    team_pct = float(own_seen.mean() * 100.0)
    legal_info = {
        "team_coverage_legal_pct": round(float(own_seen[legal].mean() * 100.0), 2),
        "gcs_delivered_coverage_legal_pct": round(
            float((gcs_latest_u_s[legal] >= 0).mean() * 100.0), 2
        ),
        "legal_target_cell_count": int(legal.size),
    }
    return team_pct, legal_info
