"""Shared policy constraints encoded in the local observation tail."""
import torch
from torch.nn import functional as F


def valid_destinations(observation, destinations):
    mask = observation[..., -destinations:] > .5
    mask = mask.clone()
    mask &= (observation[...,9]>.5).unsqueeze(-1)
    mask[..., 0] = True
    return mask


def masked_log_probabilities(logits, mask=None):
    logits = logits.float()
    if mask is not None:
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    return F.log_softmax(logits, dim=-1)


def canonical_continuous(continuous, observation, destination, *, learn_power=True):
    active = (observation[..., 9] > .5).to(continuous.dtype)
    if continuous.shape[-1] == 2:
        # Motor-only Q1-Clean policy: last coordinate is vy, NOT a TX-power head.
        return continuous * active[..., None]
    return torch.cat((continuous[..., :-1] * active[..., None],
                      continuous[..., -1:] * (active * (destination != 0) * learn_power)[..., None]), -1)


def joint_action(continuous, destination, destinations, *, learn_power=True):
    if not learn_power and continuous.shape[-1] > 2:
        # Historic 3D/4D packet+RF ABI only. Never zero the motor y coordinate.
        continuous = torch.cat((continuous[..., :-1], continuous[..., -1:] * 0), -1)
    return torch.cat((continuous, F.one_hot(destination, destinations)), -1)
