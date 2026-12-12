"""Run the existing causal probe with the explicit shared-actor BatchNorm trial.

CLI is the same as audit/v396_matd3_followup/measure_matd3.py. This is an
ablation harness, not a new production default or checkpoint architecture.
Primary saturation is measured in deployment/eval mode using running stats.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import torch
from baselines_clean import matd3_benchmarl_fp32 as learner_module

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v396_matd3_followup'))
from audit.v396_matd3_followup import measure_matd3 as probe
from audit.v397_followup.actor_batch_norm_trial import BatchNormMATD3Trial, HiddenBatchNormMATD3Trial


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--bn-placement',choices=('penultimate','hidden'),default='penultimate')
    options,remaining=parser.parse_known_args()
    if options.out.exists():
        raise FileExistsError(options.out)
    if '--actor-feature-norm' in sys.argv or '--experimental-actor-feature-norm' in sys.argv:
        raise ValueError('BatchNorm and unit feature norm are separate controlled trials')
    base_class=probe.CanonicalMATD3FP32
    base_stats=probe.actor_stats
    base_trace=probe.Trace
    original_runner_class=learner_module.CanonicalMATD3FP32
    trial_class=HiddenBatchNormMATD3Trial if options.bn_placement=='hidden' else BatchNormMATD3Trial
    original_argv=sys.argv[:]

    def measured_stats(agent,obs,valid=None):
        assert not agent.actor.training and not agent.target_actor.training
        before=int(agent.actor_bn.num_batches_tracked)
        result=base_stats(agent,obs,valid)
        after=int(agent.actor_bn.num_batches_tracked)
        assert before==after,'diagnostic forward changed running statistics'
        result['batch_norm']={
            'measurement_mode':'eval_running_statistics',
            'num_batches_tracked':after,
            'target_num_batches_tracked':int(agent.target_actor_bn.num_batches_tracked),
            'running_mean_abs_max':agent.actor_bn.running_mean.abs().max().item(),
            'running_var_min':agent.actor_bn.running_var.min().item(),
            'running_var_max':agent.actor_bn.running_var.max().item(),
            'gamma_abs_max':agent.actor_bn.weight.abs().max().item(),
            'beta_abs_max':agent.actor_bn.bias.abs().max().item(),
            'layer_count':len(agent.actor_bns),
            'target_running_stats_equal':all(torch.equal(getattr(source,k),getattr(target,k))
                for source,target in zip(agent.actor_bns,agent.target_actor_bns)
                for k in ('running_mean','running_var','num_batches_tracked')),
        }
        return result

    class BatchNormTrace(base_trace):
        def add(self,batch,result=None):
            super().add(batch,result)
            raw=self.last_raw
            if raw is not None and raw.grad is not None:
                z=raw[...,:self.agent.cont_dim].detach().reshape(*batch['obs'].shape[:2],self.agent.cont_dim)
                active=self.agent.adapter.get_alive_mask(batch['obs'])
                if 'valid_mask' in batch:
                    active=active & batch['valid_mask'].bool().unsqueeze(-1)
                mask=active.unsqueeze(-1) & self.agent._pre_tanh_learned_mask.bool().view(1,1,-1)
                selected=z[mask]
                value=(100*(selected.tanh().abs()>.99).float().mean()).item() if selected.numel() else None
                self.rows[-1]['last_training_minibatch_tanh099_pct_active']=value
                print('BATCHNORM_TRAIN_DIAGNOSTIC',json.dumps({'update':self.agent.update_steps,
                    'last_training_minibatch_tanh099_pct_active':value}),flush=True)

    probe.CanonicalMATD3FP32=trial_class
    # Runner build_agent imports this class locally; a runner attribute would
    # not affect the factory actually used by online training/evaluation.
    learner_module.CanonicalMATD3FP32=trial_class
    probe.actor_stats=measured_stats
    probe.Trace=BatchNormTrace
    sys.argv=[original_argv[0],'--out',str(options.out),*remaining]
    try:
        probe.main()
    finally:
        probe.CanonicalMATD3FP32=base_class
        learner_module.CanonicalMATD3FP32=original_runner_class
        probe.actor_stats=base_stats
        probe.Trace=base_trace
        sys.argv=original_argv
    report=json.loads(options.out.read_text())
    report['schema']='V397_BATCHNORM_MATD3_MEASURED_TRIAL'
    report['base_matd3_sha256']=probe.digest(inspect.getfile(base_class))
    report['batch_norm_wrapper_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['batch_norm_trial_sha256']=probe.digest(inspect.getfile(BatchNormMATD3Trial))
    report['trial_configuration']={
        'placement':options.bn_placement,
        'placement_definition':('one BatchNorm1d after final hidden ReLU, before shared continuous/discrete final affine'
            if options.bn_placement=='penultimate' else 'Linear -> BatchNorm1d -> ReLU at each hidden layer; output Linear unchanged'),
        'affine':True,'eps':1e-5,'momentum':.1,'track_running_stats':True,
        'actor_sharing':'shared only','critic_normalization':'unchanged, no BatchNorm',
        'batch_statistics_population':'alive and valid replay agent rows only',
        'singleton_policy':'use running statistics; do not update buffers',
        'target_statistics':'eval mode, exact copy on delayed actor updates',
        'primary_saturation_mode':'eval with running statistics',
        'last_training_minibatch_metric':'pre-optimizer forward on the last actor update; different population from offline eval',
        'production_checkpoint_supported':False,'zero_sync_claim':False,
    }
    options.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('BATCHNORM_PROBE_COMPLETED',options.out,flush=True)


if __name__=='__main__':main()
