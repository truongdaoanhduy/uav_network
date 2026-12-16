"""Retirement masks for historical generic-observation vanilla learners."""
import torch


def alive(obs):
    return obs[...,9]>.5 if obs.shape[-1]>9 else torch.ones_like(obs[...,0],dtype=torch.bool)


def continuous(action,obs):
    active=alive(obs)[...,None]
    motion=torch.where(active,action[...,:2],torch.zeros_like(action[...,:2]))
    rf=torch.where(active,action[...,2:],-torch.ones_like(action[...,2:]))
    return torch.cat([motion,rf],-1)


def destinations(mask,obs):
    result=mask.bool() & alive(obs)[...,None]
    result[...,0]=True
    return result
