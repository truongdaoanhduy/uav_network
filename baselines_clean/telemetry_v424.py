"""V424 optional delivery; source logs remain canonical and local on failures."""
from pathlib import Path
import json
import hashlib
import os
from baselines_clean.log_archiver_v420 import LogArchiverV420
from baselines_clean.v419_actor_bank import _atomic_json
from baselines_clean.wandb_retry_v424 import RetryingThreeSectionV424


class LogArchiverV424(LogArchiverV420):
    JSON_COMPRESSION_LEVEL = 12
    def _candidates(self, force=False):
        result = super()._candidates(force=force)
        # Canonical Zstd shards and the derived Parquet view travel together.
        for index in tuple(result):
            if index.name != 'index.json':
                continue
            for entry in json.loads(index.read_text())['shards']:
                name = entry.get('parquet_file')
                if name is None:
                    continue
                if Path(name).name != name:
                    raise ValueError('Unsafe Parquet archive path')
                parquet = index.parent/name
                if hashlib.sha256(parquet.read_bytes()).hexdigest() != entry['parquet_sha256']:
                    raise ValueError('Parquet analysis view hash mismatch')
                result.append(parquet)
        import zstandard as zstd
        from baselines_clean.compressed_journal_v420 import _atomic
        folder = self.root/'compressed_json'
        for name in ('complete_v424.json', 'interrupted_v424.json', 'v424_runtime_contract.json'):
            path = self.root/name
            if not path.is_file():
                continue
            raw = path.read_bytes(); json.loads(raw)
            digest = hashlib.sha256(raw).hexdigest()
            target = folder/(name+'.zst')
            if self.json_hashes.get(name) != digest or not target.exists():
                _atomic(target, zstd.ZstdCompressor(level=12, write_checksum=True).compress(raw))
                self.json_hashes[name] = digest
            result.append(target)
        return sorted(result)


def reporter(args, root, *, algo, seed=44, train_envs=1024, resume_step=None, horizon=None):
    eff_horizon = int(horizon if horizon is not None else (getattr(args, 'horizon', None) or 200))
    return RetryingThreeSectionV424(Path(root), project=args.wandb_project,
        entity=args.wandb_entity, algo=algo, seed=seed,
        name=os.environ.get('WANDB_RUN_NAME') or None,
        training_resume_step=resume_step, config=dict(num_envs=train_envs,
            horizon=eff_horizon,
            scenario='V424_HARD_BOUNDARY_ZHANG_MAX_1', reduced_smoke=args.profile == 'smoke'))


def archiver(args, root):
    value = LogArchiverV424(root, repo_id=args.hf_log_repo,
        repo_visibility=args.hf_log_visibility,
        prefix=getattr(args, 'hf_run_prefix', None),
        minimum_bytes=getattr(args, 'log_archive_bytes', 8*1024*1024),
        upload_interval_s=getattr(args, 'hf_upload_interval_s', 180))
    with value.lock:
        value.state['compression'] = dict(journals='zstd-12', standard_json='zstd-12',
            v424_json='zstd-12', parquet='zstd-12')
        _atomic_json(value.state_path, value.state)
    return value
