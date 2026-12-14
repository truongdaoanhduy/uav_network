"""Single authoritative Warp DS fusion; Zhang MAX + Xue upload AoI."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67
if HAS_WARP:
    from .mission_v79_ds import (_ds_v79,_xue_discounted_count_v395,
        _discount_ds_mass_v395,_combine_ds_masses_v395)

    from .ds_log_commonality_v414 import (_logq_counts_asym_v414, _discount_logq_v414,
        _mass_from_logq_v414, _counts_from_logq_v414)

    @wp.func
    def _fuse_uq88_v364(net:NetworkBuffersV67,e:int,receiver:int,cid:int,t:int,
                        logmf:wp.float64,logme:wp.float64,eta:float,static_raw_count:int,
                        zhang_max:int)->wp.vec3:
        if static_raw_count!=0:
            if zhang_max==0 and eta>0.0 and wp.isfinite(logmf) and wp.isfinite(logme):
                result=wp.vec3(0.0,0.0,0.0)
                for org in range(6):
                    if int(net.ledger_gen[e,receiver,org,cid])<0:
                        continue
                    p=float(net.ledger_pos[e,receiver,org,cid])
                    n=float(net.ledger_neg[e,receiver,org,cid])
                    if p+n<=0.0:
                        continue
                    age=0.0 if receiver==org else wp.max(0.0,float(net.ledger_rx_age_s[e,receiver,org,cid]))
                    result+=_discount_logq_v414(_logq_counts_asym_v414(p,n,logmf,logme),eta*age)
                return _mass_from_logq_v414(result)
            positive=float(0.0)
            negative=float(0.0)
            for org in range(6):
                if int(net.ledger_gen[e,receiver,org,cid])<0:
                    continue
                age=0.0 if receiver==org else wp.max(0.0,float(net.ledger_rx_age_s[e,receiver,org,cid]))
                pos=float(net.ledger_pos[e,receiver,org,cid])
                neg=float(net.ledger_neg[e,receiver,org,cid])
                if eta>0.0 and age>0.0 and wp.isfinite(logmf) and wp.isfinite(logme):
                    q=_discount_logq_v414(_logq_counts_asym_v414(pos,neg,logmf,logme),eta*age)
                    counts=_counts_from_logq_v414(q,float(logmf),float(logme))
                    pos=counts[0];neg=counts[1]
                else:
                    pos=_xue_discounted_count_v395(pos,age,eta,wp.float32(logmf))
                    neg=_xue_discounted_count_v395(neg,age,eta,wp.float32(logme))
                if zhang_max!=0:
                    positive=wp.max(positive,pos)
                    negative=wp.max(negative,neg)
                else:
                    positive+=pos
                    negative+=neg
            return _ds_v79(positive,negative,logmf,logme)
        # Legacy decaying UQ8.8 compatibility (not Zhang raw-count mode).
        p=float(0.0)
        n=float(0.0)
        for org in range(6):
            if int(net.ledger_gen[e,receiver,org,cid])<0:
                continue
            age=wp.max(0.0,float(t-int(net.ledger_gen[e,receiver,org,cid])))
            weight=wp.exp(-eta*age)*(1.0/256.0)
            plus=float(net.ledger_pos[e,receiver,org,cid])*weight
            minus=float(net.ledger_neg[e,receiver,org,cid])*weight
            # D5-07: same MAX/SUM selector as raw-count Zhang mode. This
            # legacy UQ8.8 mode remains separately guarded by param.validate.
            if zhang_max!=0:
                p=wp.max(p,plus)
                n=wp.max(n,minus)
            else:
                p+=plus
                n+=minus
        return _ds_v79(p,n,logmf,logme)
