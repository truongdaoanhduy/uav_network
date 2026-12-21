"""Read-only episode summaries; no missing episodes or N/A values become zero."""
import math

FIELDS=('mean_episode_length','std_episode_return','episode_return_p25',
        'episode_return_median','episode_return_p75','full15_success_rate')


def episode_summary(rows, *, target_count: int = 25):
    if not rows:return dict.fromkeys(FIELDS)
    returns=[float(r['episode_return']) for r in rows]
    if any(not math.isfinite(v) for v in returns):raise ValueError('Nonfinite episode return')
    ordered=sorted(returns);n=len(ordered);mean=math.fsum(returns)/n
    def quantile(q):
        index=(n-1)*q;lo=int(index);hi=min(lo+1,n-1)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)
    lengths=[r.get('episode_length') for r in rows]
    if any(v is not None and (isinstance(v,bool) or not isinstance(v,(int,float))
            or not math.isfinite(v) or v<1) for v in lengths):
        raise ValueError('Invalid completed episode length')
    return dict(mean_episode_length=(math.fsum(lengths)/n if all(v is not None for v in lengths) else None),
        std_episode_return=math.sqrt(math.fsum((v-mean)**2 for v in returns)/n),
        episode_return_p25=quantile(.25),episode_return_median=quantile(.5),
        episode_return_p75=quantile(.75),
        full15_success_rate=sum(float(r['gcs_true_targets'])>=target_count for r in rows)/n)
