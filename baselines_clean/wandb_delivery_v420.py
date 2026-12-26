"""W&B delivery failures preserve local scalars and never abort optimization."""
import json
import os
import warnings
from numbers import Real
from baselines_clean.journal_v420 import read_jsonl_lines,replace_jsonl,append_records
from baselines_clean.v419_actor_bank import _atomic_json
from baselines_clean.wandb_curves_v425 import compute_training_episodes


class SafeWandbDeliveryV420:
    def delivery_error(self,operation,error):
        self._delivery_retry_pending_v421=True
        # SDK errors may contain request metadata. Persist type, not credentials.
        status=dict(schema='V420_WANDB_DELIVERY_STATUS_1',operation=operation,
                    error_type=type(error).__name__,local_source_retained=True,
                    remote_delivery_confirmed=False)
        _atomic_json(self.run_dir/'wandb_delivery_status.json',status)
        warnings.warn(f'W&B {operation} failed ({type(error).__name__}); local metrics retained',
                      RuntimeWarning,stacklevel=2)

    @staticmethod
    def scalar_point_key(point):
        keys=[(phase,int(point[key])) for phase,key in (
            ('train','Training/vector_step'),('eval','Evaluation/vector_step'),
            ('test','Test/best_actor_step')) if key in point]
        if len(keys)!=1:raise ValueError('Scalar delivery point requires exactly one phase step')
        return keys[0]

    @staticmethod
    def _point_step(point, default=None):
        for k in ('Training/vector_step', 'Evaluation/vector_step', 'Test/best_actor_step'):
            if point.get(k) is not None:
                return point[k]
        return default

    def spool_scalars(self,point):
        scalar_point={k:v for k,v in point.items() if v is None or (isinstance(v,Real) and not isinstance(v,bool))}
        if scalar_point:
            path=self.run_dir/'wandb_pending_scalars.jsonl'
            if getattr(self,'_spooled_keys_v421',None) is None:
                self._spooled_keys_v421={self.scalar_point_key(json.loads(line))
                    for line in read_jsonl_lines(path,repair_tail=True)}
            key=self.scalar_point_key(scalar_point)
            if key not in self._spooled_keys_v421:
                append_records(path,[scalar_point]);self._spooled_keys_v421.add(key)

    def retry_failed_delivery(self):
        if not getattr(self,'_delivery_retry_pending_v421',False):return True
        if self.run is None:return False
        self._delivery_retry_pending_v421=False
        self.replay_spool()
        if getattr(self,'_delivery_retry_pending_v421',False):return False
        pending=getattr(self,'_pending_test_v421',None)
        if pending is not None and not self.data['test_published']:
            if not self.emit_test(pending,spool=False):return False
        return not getattr(self,'_delivery_retry_pending_v421',False)

    def safe_log(self,point):
        if self.run is None:return False
        point=dict(point)
        vector_step=self._point_step(point)
        if vector_step is not None:
            point['env_step']=int(vector_step)*self.data['train_envs']
            point['training_episodes']=compute_training_episodes(
                vector_step,self.data['train_envs'],int(self.data.get('horizon') or 200))
        try:self.run.log(point)
        except Exception as error:
            self.delivery_error('log',error)
            # Keep the live SDK handle; retry retained points on the next emit.
            return False
        return True

    def prune_spool(self,step):
        path=self.run_dir/'wandb_pending_scalars.jsonl'
        rows=read_jsonl_lines(path,repair_tail=True)
        kept=[]
        for line in rows:
            point=json.loads(line)
            value=self._point_step(point)
            if value is not None and value<=step:kept.append(line)
        if kept!=rows:replace_jsonl(path,kept)
        self._spooled_keys_v421=None

    def replay_spool(self,training_resume_step=None):
        for line in read_jsonl_lines(self.run_dir/'wandb_pending_scalars.jsonl',repair_tail=True):
            point=json.loads(line)
            if 'Training/vector_step' in point:
                if training_resume_step is not None and point['Training/vector_step']>training_resume_step:continue
                self.replayed_training_points+=int(self.emit_training(point,spool=False))
            elif 'Evaluation/vector_step' in point:self.replayed_evaluation_points+=self.emit_evaluation([point],spool=False)
            elif 'Test/best_actor_step' in point:self.emit_test(point,spool=False)
            if getattr(self,'_delivery_retry_pending_v421',False):break

    def close(self):
        if self.run is None:return
        pending_delivered=self.retry_failed_delivery()
        if hasattr(self,'_sync_run_summary'):self._sync_run_summary()
        try:self.run.finish()
        except Exception as error:
            self.delivery_error('finish',error)
            self.data['delivery_pending']=True
            _atomic_json(self.path,self.data)
        else:
            self.data['delivery_pending']=not pending_delivered
            _atomic_json(self.path,self.data)
        finally:
            self.run=None
