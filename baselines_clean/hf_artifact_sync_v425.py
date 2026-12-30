"""Full HuggingFace Public artifact sync, streaming checkpoint upload, and --resume-from-hf."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

from baselines_clean.v419_actor_bank import _atomic_json

STATE_FILE = 'hub_artifact_sync_state_v425.json'
MANIFEST_FILE = 'artifact_manifest_v425.json'
LATEST_POINTER = 'LATEST_SESSION.json'
TOP_JSON_FILES = (
    'v424_runtime_contract.json',
    'complete_v424.json',
    'interrupted_v424.json',
    'best_validation.json',
    'heldout_test.json',
    'top20_validation.json',
    'wandb_three_sections_run.json',
    'wandb_pending_scalars.jsonl',
    'wandb_delivery_status.json',
    'RESUME_LINEAGE.json',
)


def _sha256_stream(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _discover_artifacts(root: Path, *, include_session: bool = True) -> list[Path]:
    found: list[Path] = []
    for name in TOP_JSON_FILES:
        p = root / name
        if p.is_file():
            found.append(p)
    for pattern in ('validation_step*.json', 'validation_top20_step*.json'):
        found.extend(sorted(p for p in root.glob(pattern) if p.is_file()))
    for subdir in ('actor_bank', 'top20_bank', 'precomputed_val_v425'):
        folder = root / subdir
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix in ('.pt', '.json'):
                    found.append(p)
    learner = root / 'learner.pt'
    if learner.is_file():
        found.append(learner)
    if include_session:
        session = root / 'session.pt'
        if session.is_file():
            found.append(session)
    return sorted(set(found))


def _resolve_hf_token(token: str | None = None) -> str:
    if token is not None:
        return str(token).strip()
    for key in ('HF_TOKEN', 'HUGGINGFACE_HUB_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        val = (os.environ.get(key) or '').strip()
        if val:
            return val
    return ''


def _safe_dest_path(dest: Path, rel: str) -> Path:
    target = (dest / rel).resolve()
    if not target.is_relative_to(dest):
        raise ValueError(f'Unsafe relative path in HF manifest: {rel!r}')
    return target


def _ensure_repo(api: Any, repo_id: str, visibility: str) -> None:
    if visibility not in ('public', 'private'):
        raise ValueError(f'Invalid HF visibility: {visibility!r}')
    want_private = (visibility == 'private')
    try:
        info = api.repo_info(repo_id=repo_id, repo_type='dataset')
    except Exception:
        info = None
    if info is None or getattr(info, 'private', None) is None:
        api.create_repo(repo_id=repo_id, repo_type='dataset',
                        private=want_private, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type='dataset')
    if bool(info.private) != want_private:
        raise ValueError('HF artifact repository visibility differs from explicit contract')


def preflight_hf_sync_v425(
    repo_id: str,
    *,
    visibility: str = 'public',
    token: str | None = None,
    api: Any = None,
) -> dict[str, Any]:
    """Fail fast before Warp compile/training if HF_TOKEN is missing, invalid, or lacks repo access."""
    from huggingface_hub import HfApi

    tok = _resolve_hf_token(token)
    if api is None and not tok:
        raise RuntimeError(
            f'HF_TOKEN is missing/empty for HF sync target {repo_id!r}. '
            'Update Kaggle Secret HF_TOKEN with a valid Write token before starting training.'
        )
    if api is None:
        api = HfApi(token=tok)
    try:
        who = api.whoami()
    except Exception as exc:
        raise RuntimeError(
            f'HF_TOKEN authentication failed for {repo_id!r}: {exc}. '
            'Update Kaggle Secret HF_TOKEN with a valid Write token before starting training.'
        ) from exc
    _ensure_repo(api, repo_id, visibility)
    return dict(user=who.get('name') if isinstance(who, dict) else None,
                repo_id=repo_id, visibility=visibility)



def logical_run_name_v425(root: Path | str) -> str:
    """Stable run name across ckpt/ and forked ckpt.resume_step* directories."""
    p = Path(root).resolve()
    name = p.name
    if name == 'ckpt' or name.startswith('ckpt.resume_step'):
        return p.parent.name or name
    if '.resume_step' in name:
        return name.split('.resume_step', 1)[0]
    return name


def resolve_sync_prefix(root: Path, explicit_prefix: str | None = None) -> str:
    if explicit_prefix:
        return explicit_prefix.strip('/')
    archive_state = root / 'hf_archive_state_v421.json'
    if archive_state.is_file():
        data = json.loads(archive_state.read_text(encoding='utf8'))
        if data.get('prefix'):
            return str(data['prefix']).strip('/')
    return f'runs/{root.name}'


_RETRYABLE_HF_STATUSES = frozenset({409, 412, 429, 500, 502, 503, 504})


def _create_commit_with_retry(
    api: Any,
    *,
    repo_id: str,
    operations: list[Any],
    commit_message: str,
    max_attempts: int = 5,
    base_delay: float = 1.5,
) -> Any:
    """Retry transient HF Hub commit conflicts (412/409/429/5xx) when concurrent runs share a repo."""
    for attempt in range(max_attempts):
        try:
            return api.create_commit(
                repo_id=repo_id,
                repo_type='dataset',
                operations=operations,
                commit_message=commit_message,
            )
        except Exception as exc:
            resp = getattr(exc, 'response', None)
            status = getattr(resp, 'status_code', None)
            is_retryable = (
                (isinstance(status, int) and status in _RETRYABLE_HF_STATUSES)
                or isinstance(exc, (TimeoutError, ConnectionError))
            )
            if not is_retryable or attempt + 1 >= max_attempts:
                raise
            retry_after = None
            headers = getattr(resp, 'headers', None)
            if headers and 'Retry-After' in headers:
                try:
                    retry_after = float(headers['Retry-After'])
                except (TypeError, ValueError):
                    retry_after = None
            delay = (
                max(0.1, min(retry_after, 60.0))
                if retry_after is not None
                else base_delay * (2 ** attempt) + random.uniform(0.0, 0.5)
            )
            time.sleep(delay)
    raise RuntimeError('Unreachable HF commit retry loop')


def upload_run_artifacts_v425(
    root: Path | str,
    *,
    repo_id: str,
    prefix: str | None = None,
    visibility: str = 'public',
    include_session: bool = True,
    step: int | None = None,
    run_name: str | None = None,
    token: str | None = None,
    api: Any = None,
) -> dict[str, Any]:
    """Stream-upload checkpoints, actor banks, and eval JSONs to HF without OOM."""
    from huggingface_hub import CommitOperationAdd, HfApi

    root_path = Path(root).resolve()
    state_path = root_path / STATE_FILE
    sync_prefix = resolve_sync_prefix(root_path, prefix)
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding='utf8'))
    else:
        state = dict(schema='V425_HF_ARTIFACT_SYNC_1', repo_id=repo_id,
                     visibility=visibility, prefix=sync_prefix, files={})
    if (
        state.get('repo_id') != repo_id
        or state.get('visibility') != visibility
        or state.get('prefix') != sync_prefix
    ):
        state = dict(schema='V425_HF_ARTIFACT_SYNC_1', repo_id=repo_id,
                     visibility=visibility, prefix=sync_prefix, files={})
    if api is None:
        api = HfApi(token=_resolve_hf_token(token) or None)
    _ensure_repo(api, repo_id, visibility)

    candidates = _discover_artifacts(root_path, include_session=include_session)
    pending: list[tuple[str, Path, str, int]] = []
    for path in candidates:
        rel = path.relative_to(root_path).as_posix()
        digest = _sha256_stream(path)
        size = path.stat().st_size
        if state['files'].get(rel, {}).get('sha256') != digest:
            pending.append((rel, path, digest, size))

    if not pending:
        return dict(state, uploaded=0)

    # Upload supporting artifacts (banks, contract, W&B files) before session.pt + LATEST_SESSION.json.
    pending.sort(key=lambda item: (1 if item[0] == 'session.pt' else 0, item[0]))

    # Batch smaller files together; stream large .pt files via str(path) so RAM stays low.
    effective_run_name = run_name or logical_run_name_v425(root_path)
    for offset in range(0, len(pending), 32):
        batch = pending[offset:offset + 32]
        ops = []
        confirmed: dict[str, dict[str, Any]] = {}
        for rel, path, digest, size in batch:
            ops.append(CommitOperationAdd(
                path_in_repo=f'{sync_prefix}/{rel}',
                path_or_fileobj=str(path),
            ))
            confirmed[rel] = dict(sha256=digest, bytes=size)
        merged_files = {**state['files'], **confirmed}
        manifest = dict(
            schema='V425_HF_ARTIFACT_MANIFEST_1',
            repo_id=repo_id,
            visibility=visibility,
            prefix=sync_prefix,
            step=step,
            files=merged_files,
        )
        ops.append(CommitOperationAdd(
            path_in_repo=f'{sync_prefix}/{MANIFEST_FILE}',
            path_or_fileobj=json.dumps(manifest, indent=2, sort_keys=True).encode('utf8'),
        ))
        if 'session.pt' in confirmed:
            pointer = dict(
                schema='V425_HF_LATEST_SESSION_1',
                run_name=effective_run_name,
                prefix=sync_prefix,
                step=step,
                session_sha256=confirmed['session.pt']['sha256'],
            )
            ops.append(CommitOperationAdd(
                path_in_repo=(
                    f'runs/{effective_run_name}/{LATEST_POINTER}'
                    if sync_prefix.startswith('runs/')
                    else (f'{sync_prefix.rsplit("/", 1)[0]}/{LATEST_POINTER}' if '/' in sync_prefix else f'{sync_prefix}/{LATEST_POINTER}')
                ),
                path_or_fileobj=json.dumps(pointer, indent=2, sort_keys=True).encode('utf8'),
            ))
        result = _create_commit_with_retry(
            api,
            repo_id=repo_id,
            operations=ops,
            commit_message=f'V425 artifact sync {root_path.name} ({len(batch)} files)',
        )
        state['files'] = merged_files
        state['last_commit'] = str(getattr(result, 'oid', ''))
        state['prefix'] = sync_prefix
        _atomic_json(state_path, state)
    return dict(state, uploaded=len(pending))


def _restore_jsonl_from_zst_archives(root: Path) -> None:
    import zstandard as zstd

    for journal in ('fig10_training_episodes.jsonl', 'fig10_training_windows.jsonl',
                    'training_diagnostics.jsonl'):
        target = root / journal
        if target.is_file() and target.stat().st_size > 0:
            continue
        for suffix in ('.shards', '.archive'):
            archive_folder = root / (journal + suffix)
            index_path = archive_folder / 'index.json'
            if not index_path.is_file():
                continue
            index = json.loads(index_path.read_text(encoding='utf8'))
            dctx = zstd.ZstdDecompressor()
            tmp = target.with_suffix(target.suffix + '.tmp')
            wrote_any = False
            shards = index.get('shards', [])
            missing = []
            resolved_shards = []
            archive_root = archive_folder.resolve()
            for shard in shards:
                shard_file = _safe_dest_path(archive_root, str(shard['file']))
                if not shard_file.is_file():
                    missing.append(str(shard['file']))
                else:
                    resolved_shards.append((shard, shard_file))
            if missing:
                raise FileNotFoundError(
                    f'Missing {len(missing)} archive shard(s) for {journal}: {missing[:3]}'
                )
            try:
                with tmp.open('wb') as dst:
                    for shard, shard_file in resolved_shards:
                        with shard_file.open('rb') as src:
                            if shard.get('compression') == 'zstd':
                                dctx.copy_stream(src, dst)
                            else:
                                shutil.copyfileobj(src, dst, length=1024 * 1024)
                        wrote_any = True
                if wrote_any and tmp.stat().st_size > 0:
                    os.replace(tmp, target)
                    break
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)


def download_resume_bundle_v425(
    repo_id: str,
    *,
    local_dir: Path | str,
    prefix: str | None = None,
    run_name: str | None = None,
    token: str | None = None,
    api: Any = None,
) -> Path:
    """Download session.pt, actor_bank, top20_bank, and Fig10 journals from HF Public."""
    from huggingface_hub import HfApi, hf_hub_download

    dest = Path(local_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    tok = _resolve_hf_token(token) or None
    if api is None:
        api = HfApi(token=tok)

    from huggingface_hub.errors import EntryNotFoundError

    def _resolve_from_latest_pointer() -> str:
        candidates = []
        if prefix:
            clean_p = prefix.strip('/')
            if not clean_p.startswith('runs/'):
                parent = clean_p.rsplit('/', 1)[0] if '/' in clean_p else clean_p
                candidates.append(f'{parent}/{LATEST_POINTER}')
        if run_name:
            candidates.append(f'runs/{run_name}/{LATEST_POINTER}')
        if not candidates:
            raise ValueError('Provide --hf-run-prefix or a checkpoint directory name for --resume-from-hf')
        last_err: Exception | None = None
        for ptr_path in dict.fromkeys(candidates):
            try:
                ptr_local = hf_hub_download(
                    repo_id=repo_id, repo_type='dataset', filename=ptr_path, token=tok,
                )
                ptr = json.loads(Path(ptr_local).read_text(encoding='utf8'))
                return str(ptr['prefix']).strip('/')
            except EntryNotFoundError as exc:
                last_err = exc
        assert last_err is not None
        raise last_err

    resolved_prefix = prefix.strip('/') if prefix else None
    manifest_local = None
    if resolved_prefix:
        try:
            manifest_local = hf_hub_download(
                repo_id=repo_id, repo_type='dataset',
                filename=f'{resolved_prefix}/{MANIFEST_FILE}', token=tok,
            )
        except EntryNotFoundError:
            if not run_name:
                raise
            resolved_prefix = _resolve_from_latest_pointer()
    else:
        resolved_prefix = _resolve_from_latest_pointer()

    if manifest_local is None:
        manifest_local = hf_hub_download(
            repo_id=repo_id, repo_type='dataset',
            filename=f'{resolved_prefix}/{MANIFEST_FILE}', token=tok,
        )
    manifest = json.loads(Path(manifest_local).read_text(encoding='utf8'))
    files_meta: dict[str, dict[str, Any]] = manifest.get('files', {})
    if 'session.pt' not in files_meta:
        raise FileNotFoundError(f'No session.pt found in HF manifest under {resolved_prefix}')

    for rel, meta in files_meta.items():
        if not (rel in ('session.pt', 'v424_runtime_contract.json',
                        'wandb_three_sections_run.json', 'wandb_pending_scalars.jsonl')
                or rel.startswith('actor_bank/') or rel.startswith('top20_bank/')
                or rel.startswith('precomputed_val_v425/')):
            continue
        cached = hf_hub_download(
            repo_id=repo_id, repo_type='dataset',
            filename=f'{resolved_prefix}/{rel}', token=tok,
        )
        target = _safe_dest_path(dest, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
        if _sha256_stream(target) != meta['sha256']:
            raise ValueError(f'SHA-256 mismatch for downloaded HF artifact: {rel}')

    # Also pull compressed Fig10/training shards (.shards and legacy .archive) so lossless history carries forward.
    try:
        log_manifest_local = hf_hub_download(
            repo_id=repo_id, repo_type='dataset',
            filename=f'{resolved_prefix}/archive_manifest_v421.json', token=tok,
        )
    except EntryNotFoundError:
        log_manifest_local = None
    if log_manifest_local is not None:
        log_files = json.loads(Path(log_manifest_local).read_text(encoding='utf8')).get('files', {})
        allowed_prefixes = (
            'fig10_training_episodes.jsonl.shards/',
            'fig10_training_windows.jsonl.shards/',
            'training_diagnostics.jsonl.shards/',
            'fig10_training_episodes.jsonl.archive/',
            'fig10_training_windows.jsonl.archive/',
            'training_diagnostics.jsonl.archive/',
        )
        for rel, expected_sha in log_files.items():
            if not rel.startswith(allowed_prefixes) or rel.endswith('.parquet'):
                continue
            cached = hf_hub_download(
                repo_id=repo_id, repo_type='dataset',
                filename=f'{resolved_prefix}/{rel}', token=tok,
            )
            target = _safe_dest_path(dest, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)
            if isinstance(expected_sha, str) and len(expected_sha) == 64:
                if _sha256_stream(target) != expected_sha:
                    raise ValueError(f'SHA-256 mismatch for downloaded HF log shard: {rel}')
        _restore_jsonl_from_zst_archives(dest)

    return dest / 'session.pt'


def cleanup_synced_local_artifacts_v425(root: Path | str, *, keep_session: bool = False) -> list[str]:
    """Delete local heavy checkpoint files ONLY after their exact SHA-256 is synced to HF."""
    root_path = Path(root).resolve()
    state_path = root_path / STATE_FILE
    if not state_path.is_file():
        return []
    synced = json.loads(state_path.read_text(encoding='utf8')).get('files', {})
    removed: list[str] = []
    targets = ['learner.pt'] + ([] if keep_session else ['session.pt'])
    for rel in targets:
        path = root_path / rel
        if not path.is_file() or rel not in synced:
            continue
        if _sha256_stream(path) == synced[rel].get('sha256'):
            path.unlink()
            removed.append(rel)
    return removed
