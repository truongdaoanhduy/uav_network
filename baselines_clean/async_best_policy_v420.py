"""Persist the evaluated actor, independent of the learner's later updates."""
from pathlib import Path
import math
from baselines_clean.unified_e2e_common_v414 import _atomic_torch_save


class AsyncBestPolicy:
    def __init__(self,args):
        self.root=Path(args['checkpoint_dir']) if args.get('checkpoint_dir') else None
        self.algo=args['algo'];self.seed=int(args['seed'])
        self.best=float(args.get('_resume_best_eval_return',-float('inf')))

    def capture(self,metrics,actor_state):
        score=float(metrics['eval_return_mean'])
        if not math.isfinite(score):raise ValueError('Nonfinite async evaluation return')
        if score<=self.best:return False
        if self.root is not None:
            _atomic_torch_save(dict(schema='V420_ASYNC_BEST_ACTOR_1',policy_only=True,
                algo=self.algo,seed=self.seed,train_outer_step=int(metrics['train_outer_step']),
                eval_return_mean=score,actor_state_dict=actor_state),
                self.root/f'{self.algo}_seed{self.seed}_best_async_actor.pt')
        self.best=score
        return True


def print_async_eval(metrics):
    from baselines_clean.unified_e2e_training_v414 import _fmt_eval_optional_v405 as fmt
    print(f"  [EVAL async@{int(metrics['train_outer_step'])}] "
          f"ret={metrics['eval_return_mean']:.3f} "
          f"aoi={fmt(metrics.get('eval_aoi_mean'))} "
          f"pdr_cutoff={fmt(metrics.get('eval_gcs_cutoff_pdr_pct',metrics.get('eval_matured_pdr_pct')))}% "
          f"pending_ttl={fmt(metrics.get('eval_unmatured_packets_at_cutoff'))}",flush=True)


def async_eval_worker_v420(args,device,input_queue,output_queue):
    """Observe the frozen worker's actual dequeued snapshot and final result."""
    from baselines_clean.unified_e2e_evaluation_v414 import _async_eval_worker
    best=AsyncBestPolicy(args)
    class Inputs:
        actor_state=None
        def record(self,item):
            if item is not None:self.actor_state=item[1]
            return item
        def get(self):return self.record(input_queue.get())
        def get_nowait(self):return self.record(input_queue.get_nowait())
    inputs=Inputs()
    class Outputs:
        def put(self,metrics):
            best.capture(metrics,inputs.actor_state)
            output_queue.put(metrics)
    _async_eval_worker(args,device,inputs,Outputs())
