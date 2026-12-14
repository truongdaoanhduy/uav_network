"""V393 research reward ablations: keep exact Zhang/CTDE baseline by default.

The global team reward is valid centralized-training information, but an
untransmitted local belief change must NOT count as GCS *delivered* information.
These two are different scientific objectives: compare without rewriting Zhang.
"""
from __future__ import annotations
import math
import torch
from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362

MODES=('zhang_oracle_v392','gcs_delivered_v393','gcs_balanced_v393','weighted_gcs_v394','gcs_c3_strict_v401')


def coefficients_v393(mode:str,local_weight_v394:float|None=None,
    gcs_weight_v394:float|None=None)->tuple[float,float]:
    """(Zhang information fraction, delivered GCS gain coefficient).

    Deliberate scientific reward *objective changes*: arbitrary weights are
    NOT policy-invariant potential-based shaping. Historical presets immutable.
    """
    if mode=='weighted_gcs_v394':
        x,y=local_weight_v394,gcs_weight_v394
        if (type(x) not in (int,float) or type(y) not in (int,float)
                or not math.isfinite(x) or not math.isfinite(y)
                or not 0.<=x<=1. or not 0.<=y<=50.):
            raise ValueError('V394 requires finite local_weight in [0,1], GCS_weight in [0,50]')
        return (float(x),float(y))
    if local_weight_v394 is not None or gcs_weight_v394 is not None:
        raise ValueError('Weight overrides require weighted_gcs_v394; presets are immutable')
    if mode=='gcs_c3_strict_v401':return (1.0,0.0)  # only GCS-verified r1+r2, no extra GCS gain
    if mode=='zhang_oracle_v392':return (1.0,2.0)
    if mode=='gcs_delivered_v393':return (0.0,2.0)
    if mode=='gcs_balanced_v393':return (0.2,24.0)  # audit hypothesis, not validated optimum
    raise ValueError('Unknown V393 reward information mode')


def compose_information_reward_v393(*,mission:torch.Tensor,
    oracle_cognitive:torch.Tensor,oracle_discovery:torch.Tensor,
    gcs_information_gain:torch.Tensor,peer_information_gain:torch.Tensor,
    radio_energy_j:torch.Tensor,mac_retry_timeouts:torch.Tensor,
    failed:torch.Tensor|None,radio_idle_baseline_j:torch.Tensor|None,
    mode:str,local_weight_v394:float|None=None,
    gcs_weight_v394:float|None=None,
    strict_idle_validation:bool=True,
    discovery_is_gcs_verified:bool=False,
    cognition_is_gcs_verified:bool=False)->torch.Tensor:
    if type(discovery_is_gcs_verified) is not bool:
        raise TypeError('discovery_is_gcs_verified must be bool')
    if type(cognition_is_gcs_verified) is not bool:
        raise TypeError('cognition_is_gcs_verified must be bool')
    local_weight,gcs_weight=coefficients_v393(mode,local_weight_v394,gcs_weight_v394)
    if mode=='gcs_c3_strict_v401' and (not cognition_is_gcs_verified or not discovery_is_gcs_verified):
        raise ValueError('gcs_c3_strict_v401 requires C3-gated cognition and verification')
    if cognition_is_gcs_verified and gcs_weight>0.:
        raise ValueError('Double-counting GCS belief: GCS-gated r1 cannot have additive delivered gain')
    if cognition_is_gcs_verified:
        # C3 strict cannot pay unrelated peer gossip credits.
        peer_information_gain=torch.zeros_like(peer_information_gain)
    if not all(x.shape==mission.shape for x in (
            oracle_cognitive,oracle_discovery,gcs_information_gain,
            peer_information_gain,radio_energy_j,mac_retry_timeouts)):
        raise ValueError('All reward component tensors must match per-world shape')
    if mode == 'gcs_c3_strict_v401':
        # V418 owner decision: exact C3-gated mission reward. Radio remains
        # funded by the battery ledger and reported independently in KPIs.
        return mission
    # C3 verified discovery is GCS-delivered credit. A mode that suppresses
    # local cognition must NOT also suppress confirmed GCS discovery.
    # For no-C3 ablations, both Zhang components remain local credit.
    local_oracle=(torch.zeros_like(oracle_cognitive) if cognition_is_gcs_verified
                  else oracle_cognitive if discovery_is_gcs_verified
                  else oracle_cognitive+oracle_discovery)
    mission_adjusted=(mission if local_weight==1. else
                      mission-(1.0-local_weight)*local_oracle)
    return _reward_from_novel_gcs_evidence_v362(
        mission_adjusted,gcs_information_gain*(gcs_weight/2.),
        peer_information_gain,radio_energy_j,mac_retry_timeouts,
        failed=failed,radio_idle_baseline_j=radio_idle_baseline_j,
        strict_idle_validation=strict_idle_validation)
