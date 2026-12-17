"""Contiguous, deterministic Val100 assignments independent of worker timing."""
from dataclasses import dataclass

POOL_ENVS=4000
VAL_EPISODES=100
CHECKPOINTS_PER_GPU=POOL_ENVS//VAL_EPISODES


@dataclass(frozen=True)
class Assignment:
    wave:int
    gpu:int
    first_checkpoint:int
    checkpoint_count:int
    allocated_envs:int=POOL_ENVS
    episodes_per_checkpoint:int=VAL_EPISODES

    def env_range(self,slot:int)->tuple[int,int]:
        if type(slot) is not int or not 0<=slot<self.checkpoint_count:
            raise ValueError('Checkpoint slot outside assigned cohort')
        return slot*100+1,(slot+1)*100


def plan_assignments(count:int,devices:list[int],*,pool_envs=None)->list[Assignment]:
    if type(count) is not int or count<0:
        raise ValueError('Invalid checkpoint count')
    if (not devices or any(type(d) is not int or d<0 for d in devices)
            or len(set(devices))!=len(devices)):
        raise ValueError('GPU devices must be distinct nonnegative indices')
    capacities={d:POOL_ENVS for d in devices} if pool_envs is None else dict(pool_envs)
    if set(capacities)!=set(devices) or any(type(n) is not int or not 100<=n<=POOL_ENVS
            or n%VAL_EPISODES for n in capacities.values()):
        raise ValueError('Pool capacities must be complete Val100 cohorts, at most 4000 envs')
    plan=[];first=0;wave=0
    while first<count:
        for gpu in devices:
            if first==count:break
            size=capacities[gpu]
            take=min(size//VAL_EPISODES,count-first)
            plan.append(Assignment(wave,gpu,first,take,size))
            first+=take
        wave+=1
    return plan


def choose_devices(spec:str,count:int)->list[int]:
    if spec=='auto':devices=list(range(count))
    else:
        try:devices=[int(s) for s in spec.split(',')]
        except ValueError as exc:raise ValueError('GPU list must contain integer indices') from exc
    plan_assignments(0,devices)
    if any(d>=count for d in devices):raise ValueError('Requested GPU is not visible')
    return devices
