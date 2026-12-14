"""Binary DS commonalities in log space; no loss of finite raw-count evidence."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    from .mission_v79_ds import _neg_expm1_v79

    @wp.func
    def _logadd_v414(a:float,b:float)->float:
        scale=wp.max(a,b)
        return scale+wp.log(wp.exp(a-scale)+wp.exp(b-scale))

    @wp.func
    def _logq_from_logs_v414(a:float,b:float,delta:float)->wp.vec3:
        # delta is computed before rounding large symmetric count products.
        da=0.0 if delta<=0.0 else -delta
        db=delta if delta<=0.0 else 0.0
        smallest=wp.min(a,b)
        norm=wp.log(wp.exp(da)+wp.exp(db)-wp.exp(smallest))
        return wp.vec3(db-norm,da-norm,smallest-norm)

    @wp.func
    def _logq_counts_sym_v414(p:float,n:float,logm:float)->wp.vec3:
        return _logq_from_logs_v414(p*logm,n*logm,(n-p)*logm)

    @wp.func
    def _logq_counts_asym_v414(p:float,n:float,lmf:wp.float64,lme:wp.float64)->wp.vec3:
        a=wp.float64(p)*lmf
        b=wp.float64(n)*lme
        return _logq_from_logs_v414(float(a),float(b),float(b-a))

    @wp.func
    def _discount_logq_v414(q:wp.vec3,eta_age:float)->wp.vec3:
        if eta_age<=0.0:return q
        log_rest=wp.log(_neg_expm1_v79(-eta_age))
        return wp.vec3(_logadd_v414(log_rest,q[0]-eta_age),
                       _logadd_v414(log_rest,q[1]-eta_age),
                       _logadd_v414(log_rest,q[2]-eta_age))

    @wp.func
    def _mass_from_logq_v414(q:wp.vec3)->wp.vec3:
        scale=wp.max(q[0],q[1])
        t=wp.exp(q[0]-scale)*_neg_expm1_v79(wp.min(0.0,q[2]-q[0]))
        f=wp.exp(q[1]-scale)*_neg_expm1_v79(wp.min(0.0,q[2]-q[1]))
        u=wp.exp(q[2]-scale)
        norm=t+f+u
        return wp.vec3(t/norm,f/norm,u/norm)

    @wp.func
    def _counts_from_logq_v414(q:wp.vec3,lmf:float,lme:float)->wp.vec2:
        p=(q[2]-q[0])/lmf if lmf< -1.0e-12 else 0.0
        n=(q[2]-q[1])/lme if lme< -1.0e-12 else 0.0
        return wp.vec2(wp.max(0.0,p),wp.max(0.0,n))
