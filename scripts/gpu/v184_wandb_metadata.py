"""Persist honest, non-metric run-table metadata from the live tracker itself."""
from __future__ import annotations
import math
from urllib.parse import urlparse


def kaggle_identity(account: str | None, url: str | None) -> dict:
    if bool(account) != bool(url):
        raise ValueError('Kaggle account and URL must be provided together')
    if not account:
        return {}
    parsed=urlparse(url)
    if (parsed.scheme!='https' or parsed.hostname!='www.kaggle.com'
        or parsed.params or parsed.query or parsed.fragment
        or len(parsed.path.strip('/').split('/'))!=3):
        raise ValueError('Only a canonical https://www.kaggle.com/code/<user>/<slug> notebook URL is accepted')
    _,username,kernel=parsed.path.strip('/').split('/')
    if not (username==account and kernel and '/' not in kernel):
        raise ValueError('Kaggle URL username must match account')
    return {'kaggle_account':account,'kaggle_url':url}


def runtime_label(seconds: float) -> str:
    if not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<0:
        raise ValueError('Invalid elapsed seconds')
    total=int(seconds)
    h,rem=divmod(total,3600)
    m,s=divmod(rem,60)
    return (f'{h}h ' if h else '')+(f'{m}m ' if h or m else '')+f'{s}s'


def completed_episodes(summary: dict, target: int) -> int:
    for key in ('train/training_episodes_completed','train/completed_episodes'):
        value=summary.get(key)
        if value is not None:
            if (not isinstance(value,(int,float)) or isinstance(value,bool)
                or not math.isfinite(value) or not 0<=value<=target or int(value)!=value):
                raise ValueError('Invalid training episode count')
            return int(value)
    return 0
