"""W&B delivery failures preserve local scalars and never abort optimization."""
import json
import os
import warnings
from numbers import Real
from baselines_clean.journal_v420 import read_jsonl_lines,replace_jsonl,append_records
from baselines_clean.v419_actor_bank import _atomic_json


class SafeWandbDeliveryV420:
    def delivery_error(self,operation,error):
        # SDK errors may contain request metadata. Persist type, not credentials.
        status=dict(schema='V420_WANDB_DELIVERY_STATUS_1',operation=operation,
                    error_type=type(error).__name__,local_source_retained=True,
                    remote_delivery_confirmed=False)
        _atomic_json(self.run_dir/'wandb_delivery_status.json',status)
        warnings.warn(f'W&B {operation} failed ({type(error).__name__}); local metrics retained',
                      RuntimeWarning,stacklevel=2)

    def spool_scalars(self,point):
        if all(isinstance(v,Real) for v in point.values()):
            path=self.run_dir/'wandb_pending_scalars.jsonl'
            append_records(path,[point])

    def safe_log(self,point):
        if self.run is None:return False
        point=dict(point)
        vector_step=point.get('Training/vector_step',point.get('Evaluation/vector_step',
                                                        point.get('Test/best_actor_step')))
        if vector_step is not None:point['env_step']=int(vector_step)*self.data['train_envs']
        try:self.run.log(point)
        except Exception as error:
            self.delivery_error('log',error)
            self.run=None
            return False
        return True

    def prune_spool(self,step):
        path=self.run_dir/'wandb_pending_scalars.jsonl'
        rows=read_jsonl_lines(path,repair_tail=True)
        kept=[]
        for line in rows:
            point=json.loads(line)
            value=point.get('Training/vector_step',point.get('Evaluation/vector_step',0))
            if value<=step:kept.append(line)
        if kept!=rows:replace_jsonl(path,kept)

    def replay_spool(self,training_resume_step=None):
        for line in read_jsonl_lines(self.run_dir/'wandb_pending_scalars.jsonl',repair_tail=True):
            point=json.loads(line)
            if 'Training/vector_step' in point:
                if training_resume_step is not None and point['Training/vector_step']>training_resume_step:continue
                self.replayed_training_points+=int(self.emit_training(point,spool=False))
            elif 'Evaluation/vector_step' in point:self.replayed_evaluation_points+=self.emit_evaluation([point],spool=False)

    def close(self):
        if self.run is None:return
        try:self.run.finish()
        except Exception as error:self.delivery_error('finish',error)
        else:
            self.data['delivery_pending']=False
            _atomic_json(self.path,self.data)
            self.run=None
