"""Higher-precision passive energy totals; model/physics/input tensors unchanged."""
import torch
from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe

ENERGY_KEYS=frozenset(('env_energy_j','env_battery_delta_j',
    'env_retirement_writeoff_j','env_radio_energy_j','env_avoidable_radio_j'))

def new_energy_totals(num_envs,device):
    return {key:torch.zeros(num_envs,dtype=torch.float64,device=device) for key in ENERGY_KEYS}

class PreciseEnergyEvalProbeV421(V419EvalProbe):
    def __init__(self,env):
        super().__init__(env)
        # Base recorder adds masked FP32 step values into these FP64 outputs.
        # No returned reward, observation, counter or world buffer is modified.
        self.diag_sums.update(new_energy_totals(self.n,self.device))

    def _step(self,*args,**kwargs):
        out=super()._step(*args,**kwargs)
        info=out[-1]
        for key in ENERGY_KEYS:
            name=key[4:]
            value=info.get(name)
            if (not isinstance(value,torch.Tensor) or tuple(value.shape)!=(self.n,)
                    or value.dtype!=torch.float32 or value.device!=self.device):
                raise RuntimeError('Missing/invalid passive energy measurement: '+name)
        return out

def numeric_protocol(*,canonical):
    return dict(version='V421_EVAL_NUMERIC_2',
                actor_layout='pool40x100' if canonical else 'native_cpu',
                energy_sum_dtype='float64',energy_step_dtype='float32')
