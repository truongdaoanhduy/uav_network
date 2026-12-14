"""V404 production symmetric DS FP32 specialization: no Warp float64 arguments.

This module exactly preserves the _ds_v79(logmf==logme) numerical branch.
Asymmetric-prior legacy worlds still use the original FP64 kernels.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67,SimDimsV67
if HAS_WARP:
    from .mission_v79_ds import (_neg_expm1_v79,_xue_discounted_count_v395,
        _discount_ds_mass_v395,_combine_ds_masses_v395)

    from .ds_log_commonality_v414 import (_logq_counts_sym_v414, _discount_logq_v414,
        _mass_from_logq_v414, _counts_from_logq_v414)

    @wp.func
    def _ds_sym_fp32_v404(p:float,n:float,logm:float)->wp.vec3:
        if not wp.isfinite(p) or not wp.isfinite(n) or not (p>=0.0) or not (n>=0.0) or not (logm<=0.0) or p+n<=0.0:
            return wp.vec3(0.0,0.0,1.0)
        certain_true=p>0.0 and logm< -1.0e30
        certain_false=n>0.0 and logm< -1.0e30
        if certain_true and certain_false:return wp.vec3(0.0,0.0,1.0)
        if certain_true:return wp.vec3(1.0,0.0,0.0)
        if certain_false:return wp.vec3(0.0,1.0,0.0)
        a=p*logm if p>0.0 else float(0.0)
        b=n*logm if n>0.0 else float(0.0)
        delta=(n-p)*logm
        if p<=n:
            pa=float(1.0)
            pb=wp.exp(delta)
            pu=wp.exp(b)
        else:
            pa=wp.exp(-delta)
            pb=float(1.0)
            pu=wp.exp(a)
        mt=pb*_neg_expm1_v79(a) if p>0.0 else 0.0
        me=pa*_neg_expm1_v79(b) if n>0.0 else 0.0
        norm=wp.max(1.0e-20,mt+me+pu)
        return wp.vec3(mt/norm,me/norm,pu/norm)

    @wp.func
    def _fuse_uq88_fp32_v404(net:NetworkBuffersV67,e:int,receiver:int,cid:int,t:int,
                        logm:float,eta:float,static_raw_count:int,
                        zhang_max:int)->wp.vec3:
        if static_raw_count!=0:
            if zhang_max==0 and eta>0.0 and wp.isfinite(logm):
                result=wp.vec3(0.0,0.0,0.0)
                for org in range(6):
                    if int(net.ledger_gen[e,receiver,org,cid])<0:
                        continue
                    p=float(net.ledger_pos[e,receiver,org,cid])
                    n=float(net.ledger_neg[e,receiver,org,cid])
                    if p+n<=0.0:
                        continue
                    age=0.0 if receiver==org else wp.max(0.0,float(net.ledger_rx_age_s[e,receiver,org,cid]))
                    result+=_discount_logq_v414(_logq_counts_sym_v414(p,n,logm),eta*age)
                return _mass_from_logq_v414(result)
            positive=float(0.0)
            negative=float(0.0)
            for org in range(6):
                if int(net.ledger_gen[e,receiver,org,cid])<0:
                    continue
                age=0.0 if receiver==org else wp.max(0.0,float(net.ledger_rx_age_s[e,receiver,org,cid]))
                pos=float(net.ledger_pos[e,receiver,org,cid])
                neg=float(net.ledger_neg[e,receiver,org,cid])
                if eta>0.0 and age>0.0 and wp.isfinite(logm):
                    q=_discount_logq_v414(_logq_counts_sym_v414(pos,neg,logm),eta*age)
                    counts=_counts_from_logq_v414(q,logm,logm)
                    pos=counts[0];neg=counts[1]
                else:
                    pos=_xue_discounted_count_v395(pos,age,eta,logm)
                    neg=_xue_discounted_count_v395(neg,age,eta,logm)
                if zhang_max!=0:
                    positive=wp.max(positive,pos)
                    negative=wp.max(negative,neg)
                else:
                    positive+=pos
                    negative+=neg
            return _ds_sym_fp32_v404(positive,negative,logm)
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
        return _ds_sym_fp32_v404(p,n,logm)
