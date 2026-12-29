"""Reject simulator faults before any replay or optimizer mutation.

This deliberately synchronizes one scalar per training tick. Periodic telemetry
alone cannot stop a corrupt transition from updating the learner first.
"""
import torch


@torch.no_grad()
def transition_invalid_tensor(obs, action, next_obs, reward, info):
    invalid = (info['overflow'] != 0).any()
    for value in (obs, action, next_obs, reward, info['reset_obs']):
        invalid = invalid | (~torch.isfinite(value)).any()
    return invalid


def validate_training_transition(obs, action, next_obs, reward, info):
    if bool(transition_invalid_tensor(obs, action, next_obs, reward, info)):
        raise RuntimeError('Invalid training transition: MAC overflow or '
            'non-finite observation/action/reward; stopped before replay and learning.')
