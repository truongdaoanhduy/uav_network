"""Six research metrics: Zhang Fig10 (4) + matured GCS PDR and E2E delay.

(a) episode return SUM(reward); (b) GCS true-positive targets at terminal;
(c) SUM_{400 cells} DS m_GCS(U) at terminal; (d) UAV-step safety events:
collision+obstacle proxies AND out-of-bounds violations, tracked separately.
The source of (b)/(c) and both packet metrics is the GCS, not UAV maps.
Packet reliability is calculated only on complete valid TTL-mature cohorts;
mean latency is weighted by delivered DATA count on valid cohorts.
This is training telemetry, NOT held-out evaluation.

All unfinished episode accumulators and staged rows remain on-device. One
GPU->CPU transfer per logging window captures terminal rows; no done.item()
or host read per environment step. Checkpoint state preserves partial episodes.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from baselines_clean.journal_v420 import read_jsonl_lines,replace_jsonl,append_records
from baselines_clean.compressed_journal_v420 import has_archives
from baselines_clean.episode_diagnostics_v425 import EpisodeDiagnosticsV425


_EP_FIELDS = ('episode_return', 'episode_length', 'gcs_true_targets',
              'gcs_uncertainty_sum', 'collision_uav_step_events',
              'oob_uav_step_events', 'safety_uav_step_events')


class TrainingFig10Metrics:
    def __init__(self, *, envs: int, device: torch.device, log_interval: int,
                 output_dir: Path, seed: int, start_step: int = 0,
                 restored_state: dict[str, Any] | None = None,
                 target_count: int = 25, num_cells: int = 400):
        if envs < 1 or log_interval < 1:
            raise ValueError('Invalid Fig10 buffer sizes')
        self.envs, self.device, self.log_interval = envs, device, log_interval
        self.out = Path(output_dir)
        self.seed = seed
        self.target_count = int(target_count)
        self.num_cells = int(num_cells)
        self.out.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.out / 'fig10_training_episodes.jsonl'
        self.windows_path = self.out / 'fig10_training_windows.jsonl'
        self.ep_return = torch.zeros(envs,device=device,dtype=torch.float32)
        self.ep_length = torch.zeros(envs,device=device,dtype=torch.int32)
        self.ep_coll = torch.zeros(envs,device=device,dtype=torch.float32)
        self.ep_oob = torch.zeros(envs,device=device,dtype=torch.float32)
        # fields: terminal mask + 7 reported episode values.
        self.stage = torch.zeros((log_interval,envs,8),device=device,dtype=torch.float32)
        # Pre-reset GCS DATA counters: offered, received, delay_sum_us,
        # pending, invalid, enabled, actual unique GCS arrivals (including late).
        # Int64 is essential for lossless latency.
        self.network_stage = torch.full((log_interval, envs, 7), -1,
            device=device, dtype=torch.int64)
        self._ep_diag = EpisodeDiagnosticsV425(envs=envs, log_interval=log_interval, device=device)
        self.stage_start = start_step + 1
        self.stage_filled = 0
        self.total_episodes = 0
        self.totals = {k:0.0 for k in _EP_FIELDS}
        if restored_state is not None:
            self.load_state_dict(restored_state, start_step=start_step)
            self._truncate_future_records(start_step)
        elif (self.episodes_path.exists() or self.windows_path.exists()
                or has_archives(self.episodes_path) or has_archives(self.windows_path)):
            raise ValueError('Fig10 JSONL already exists: choose new output dir or exact --resume-from')

    def observe(self, step: int, reward: torch.Tensor, done: torch.Tensor,
                info: dict, gcs_tp: torch.Tensor, gcs_u: torch.Tensor,
                network: torch.Tensor | None = None,
                step_diag: dict[str, torch.Tensor] | None = None) -> None:
        if step != self.stage_start + self.stage_filled:
            raise ValueError(f'Nonconsecutive Fig10 step {step}')
        if self.stage_filled >= self.log_interval:
            raise RuntimeError('Flush Fig10 staged rows before next step')
        for name, v in [('reward',reward),('done',done),('tp',gcs_tp),('u',gcs_u),
                        ('collision',info['collision_uav_events']),('oob',info['oob_uav_events'])]:
            if not isinstance(v,torch.Tensor) or tuple(v.shape)!=(self.envs,) or v.device!=self.device:
                raise ValueError(f'Invalid {name} Fig10 telemetry shape/device')
        if network is not None:
            if (not isinstance(network, torch.Tensor)
                    or tuple(network.shape) != (self.envs, 7)
                    or network.device != self.device or network.dtype != torch.int64):
                raise ValueError('Invalid pre-reset GCS network telemetry shape/device/dtype')
            self.network_stage[self.stage_filled].copy_(network.detach())
        else:
            # For standalone legacy Fig10 tests without a network fixture,
            # explicitly keep the network result unavailable, never fake PDR.
            self.network_stage[self.stage_filled].fill_(-1)
        terminal = done.to(torch.bool)
        self.ep_return.add_(reward.detach())
        self.ep_length.add_(1)
        self.ep_coll.add_(info['collision_uav_events'].detach())
        self.ep_oob.add_(info['oob_uav_events'].detach())
        row = self.stage[self.stage_filled]
        row[:,0].copy_(terminal.to(torch.float32))
        row[:,1].copy_(torch.where(terminal,self.ep_return,0.0))
        row[:,2].copy_(torch.where(terminal,self.ep_length.to(torch.float32),0.0))
        row[:,3].copy_(torch.where(terminal,gcs_tp.detach(),0.0))
        row[:,4].copy_(torch.where(terminal,gcs_u.detach(),0.0))
        row[:,5].copy_(torch.where(terminal,self.ep_coll,0.0))
        row[:,6].copy_(torch.where(terminal,self.ep_oob,0.0))
        row[:,7].copy_(row[:,5] + row[:,6])
        self.ep_return.masked_fill_(terminal,0.0)
        self.ep_length.masked_fill_(terminal,0)
        self.ep_coll.masked_fill_(terminal,0.0)
        self.ep_oob.masked_fill_(terminal,0.0)
        self._ep_diag.observe(self.stage_filled, terminal, step_diag)
        self.stage_filled += 1

    @torch.no_grad()
    def reset_accumulators(self, mask: torch.Tensor) -> None:
        """Zero unfinished episode accumulators for staggered warmup resets without logging."""
        m = mask.to(device=self.device, dtype=torch.bool)
        if tuple(m.shape) != (self.envs,):
            raise ValueError('Invalid Fig10 reset_accumulators mask shape')
        self.ep_return.masked_fill_(m, 0.0)
        self.ep_length.masked_fill_(m, 0)
        self.ep_coll.masked_fill_(m, 0.0)
        self.ep_oob.masked_fill_(m, 0.0)
        self._ep_diag.accum.masked_fill_(m[:, None], 0.0)

    def flush(self, end_step: int) -> dict[str, Any]:
        from baselines_clean.episode_summary_v421 import episode_summary
        if self.stage_filled == 0:
            return {**episode_summary([]),'train_outer_step_start':self.stage_start,'train_outer_step_end':int(end_step),
                    'completed_episodes':0,'cumulative_completed_episodes':self.total_episodes,
                    'mean_episode_return':None,
                    'mean_gcs_true_targets':None,'mean_gcs_uncertainty_sum':None,
                    'mean_safety_uav_step_events':None,
                    'mean_collision_uav_step_events':None,'mean_oob_uav_step_events':None,
                    'mean_gcs_matured_pdr_pct':None,'mean_gcs_e2e_delay_ms':None,
                    **{k:0 for k in ('matured_valid_episodes','matured_valid_offered',
                        'matured_valid_received','valid_delivered_data','valid_delivered_delay_sum_us',
                        'unmatured_episodes','invalid_cohort_episodes','pending_packets_at_cutoff',
                        'unavailable_network_snapshots')}}
        if end_step != self.stage_start + self.stage_filled - 1:
            raise ValueError('Fig10 flush step mismatch')
        rows = self.stage[:self.stage_filled].detach().cpu().numpy()
        net_rows = self.network_stage[:self.stage_filled].detach().cpu().numpy()
        diag_rows, diag_has = self._ep_diag.snapshot_cpu(self.stage_filled)
        events = []
        for k,w in np.argwhere(rows[:,:,0] > 0.5):
            measures = {name:float(value) for name,value in zip(_EP_FIELDS,rows[k,w,1:])}
            if not (all(math.isfinite(v) for v in measures.values())
                    and 0 <= measures['gcs_true_targets'] <= self.target_count
                    and 0 <= measures['gcs_uncertainty_sum'] <= float(self.num_cells) + 0.0001
                    and measures['collision_uav_step_events'] >= 0
                    and measures['oob_uav_step_events'] >= 0):
                raise RuntimeError('Invalid Fig10 terminal measurement; refusing to log')
            offered, received, delay_us, pending, invalid, enabled, actual_arrived = (
                int(v) for v in net_rows[k,w,:]
            )
            available = enabled != -1
            if available and (enabled != 1 or min(offered,received,delay_us,pending,actual_arrived) < 0
                              or received > offered or received > actual_arrived
                              or invalid not in (0,1)):
                raise RuntimeError('Inconsistent pre-reset GCS packet cohort telemetry')
            valid = available and invalid == 0
            matured = valid and pending == 0 and offered > 0
            net_metrics = {
                'gcs_data_offered':offered if available else None,
                'gcs_data_received':received if available else None,
                'gcs_data_unique_arrivals':actual_arrived if available else None,
                'gcs_data_delay_sum_us':delay_us if available else None,
                'gcs_pending_cohorts':pending if available else None,
                'gcs_cohort_valid':bool(valid) if available else None,
                'gcs_cohort_matured':bool(matured) if available else None,
                'gcs_matured_pdr_pct':100.0*received/offered if matured else None,
                # Numerator includes ALL unique GCS arrivals (even after TTL).
                # PDR registry's received count may exclude late arrivals.
                'gcs_e2e_delay_ms':delay_us/(1000.0*actual_arrived)
                    if valid and actual_arrived else None,
            }
            row_ev = {'train_outer_step':self.stage_start+int(k),
                      'world_id':int(w),'seed':int(self.seed),**measures,
                      **net_metrics}
            if bool(diag_has[k]):
                row_ev['diagnostics'] = self._ep_diag.row_dict(diag_rows[k, w])
            events.append(row_ev)
        append_records(self.episodes_path,events)
        window_sums = {field:sum(row[field] for row in events) for field in _EP_FIELDS}
        n = len(events)
        self.total_episodes += n
        for key in _EP_FIELDS:self.totals[key] += window_sums[key]
        matured_rows = [r for r in events if r['gcs_cohort_matured']]
        mature_offered = sum(r['gcs_data_offered'] for r in matured_rows)
        mature_received = sum(r['gcs_data_received'] for r in matured_rows)
        delay_rows = [r for r in events if r['gcs_cohort_valid']
                      and r['gcs_data_unique_arrivals'] > 0]
        valid_received = sum(r['gcs_data_unique_arrivals'] for r in delay_rows)
        delay_sum_us = sum(r['gcs_data_delay_sum_us'] for r in delay_rows)
        output = {**episode_summary(events, target_count=self.target_count),
            'train_outer_step_start':self.stage_start,
            'train_outer_step_end':end_step,
            'completed_episodes':n,
            'cumulative_completed_episodes':self.total_episodes,
            'mean_episode_return': window_sums['episode_return']/n if n else None,
            'mean_gcs_true_targets':window_sums['gcs_true_targets']/n if n else None,
            'mean_gcs_uncertainty_sum':window_sums['gcs_uncertainty_sum']/n if n else None,
            'mean_safety_uav_step_events':window_sums['safety_uav_step_events']/n if n else None,
            'mean_collision_uav_step_events':window_sums['collision_uav_step_events']/n if n else None,
            'mean_oob_uav_step_events':window_sums['oob_uav_step_events']/n if n else None,
            # Packet-weighted aggregates; NEVER average individual PDR/delay.
            'mean_gcs_matured_pdr_pct':100.0*mature_received/mature_offered
                 if mature_offered else None,
            'mean_gcs_e2e_delay_ms':delay_sum_us/(1000.0*valid_received)
                 if valid_received else None,
            'matured_valid_episodes':len(matured_rows),
            'matured_valid_offered':mature_offered,
            'matured_valid_received':mature_received,
            'valid_delivered_data':valid_received,
            'valid_delivered_delay_sum_us':delay_sum_us,
            'unmatured_episodes':sum(1 for r in events
                if r['gcs_cohort_valid'] and r['gcs_data_offered'] > 0
                and not r['gcs_cohort_matured']),
            'invalid_cohort_episodes':sum(1 for r in events
                if r['gcs_cohort_valid'] is False),
            'pending_packets_at_cutoff':sum(r['gcs_pending_cohorts'] or 0
                for r in events),
            'unavailable_network_snapshots':sum(1 for r in events
                if r['gcs_cohort_valid'] is None),
        }
        append_records(self.windows_path,[output])
        self.stage_filled = 0
        self.stage_start = end_step + 1
        return output

    def state_dict(self) -> dict[str, Any]:
        return {'schema':'V419_FIG10_TRAINING_METRICS_2',
                'envs':self.envs,'log_interval':self.log_interval,'seed':self.seed,
                'stage_start':self.stage_start,'stage_filled':self.stage_filled,
                'total_episodes':self.total_episodes,'totals':dict(self.totals),
                'ep_return':self.ep_return.detach().cpu().clone(),
                'ep_length':self.ep_length.detach().cpu().clone(),
                'ep_coll':self.ep_coll.detach().cpu().clone(),
                'ep_oob':self.ep_oob.detach().cpu().clone(),
                'stage':self.stage.detach().cpu().clone(),
                'network_stage':self.network_stage.detach().cpu().clone(),
                'episode_diag_v425':self._ep_diag.state_dict()}

    def load_state_dict(self, state: dict[str, Any], *, start_step: int) -> None:
        if (state.get('schema')!='V419_FIG10_TRAINING_METRICS_2'
                or state.get('envs')!=self.envs or state.get('log_interval')!=self.log_interval
                or state.get('seed')!=self.seed):
            raise ValueError('Fig10 resumed metrics have incompatible schema/envs/log-interval/seed')
        filled=int(state['stage_filled']);begin=int(state['stage_start'])
        if not 0<=filled<=self.log_interval or begin+filled-1!=start_step:
            raise ValueError('Fig10 staged metrics are not aligned with checkpoint step')
        for key in ('ep_return','ep_length','ep_coll','ep_oob','stage','network_stage'):
            src=state[key]
            if not isinstance(src,torch.Tensor) or src.shape!=getattr(self,key).shape or src.dtype!=getattr(self,key).dtype:
                raise ValueError(f'Fig10 checkpoint tensor {key} is incompatible')
            getattr(self,key).copy_(src.to(self.device))
        self.stage_start,self.stage_filled=begin,filled
        self.total_episodes=int(state['total_episodes'])
        self.totals={k:float(state['totals'][k]) for k in _EP_FIELDS}
        if state.get('episode_diag_v425') is not None:
            self._ep_diag.load_state_dict(state['episode_diag_v425'])

    def _truncate_future_records(self, checkpoint_step: int) -> None:
        # The checkpoint already owns every staged row since stage_start.
        # A later flush can publish terminal rows whose event step is BEFORE
        # the checkpoint. Keep only completed windows, then regenerate staged
        # rows from checkpoint state once, without duplicate terminal events.
        committed_end = self.stage_start - 1
        history={}
        for p,stepkey in [(self.episodes_path,'train_outer_step'),
                          (self.windows_path,'train_outer_step_end')]:
            old=read_jsonl_lines(p,repair_tail=True)
            kept=[]
            for line in old:
                row=json.loads(line)
                if int(row[stepkey])<=committed_end:kept.append(line)
            if len(kept)!=len(old):
                replace_jsonl(p,kept)
            history[p]=kept
        # Fail closed if a user changes checkpoint-dir and silently drops the
        # pre-checkpoint raw history. New rows alone would not be lossless.
        if self.total_episodes:
            if not history[self.episodes_path]:
                raise ValueError('Fig10 raw episode history missing for resumed checkpoint')
            if len(history[self.episodes_path]) != self.total_episodes:
                raise ValueError('Fig10 raw episode count differs from checkpoint')
        if self.stage_start>1:
            windows=history[self.windows_path]
            if not windows:
                raise ValueError('Fig10 aggregate window history missing for resumed checkpoint')
            if int(json.loads(windows[-1])['train_outer_step_end'])!=self.stage_start-1:
                raise ValueError('Fig10 aggregate window history not aligned with checkpoint')
