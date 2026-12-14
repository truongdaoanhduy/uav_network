"""Stable binary DS commonalities for finite, non-dogmatic sensor priors."""
import math


def log_commonality_counts_v414(p, n, mf, me, eta_age=0.):
    lmf, lme = math.log1p(-mf), math.log1p(-me)
    a, b = p * lmf, n * lme
    delta = (n-p)*lmf if mf == me else b-a
    da, db = (0., delta) if delta <= 0. else (-delta, 0.)
    norm = math.log(math.exp(da)+math.exp(db)-math.exp(min(a, b)))
    q = (db-norm, da-norm, min(a, b)-norm)
    if eta_age <= 0.:
        return q
    rest = math.log(-math.expm1(-eta_age))
    def mix(x):
        y = x-eta_age
        return max(rest, y)+math.log1p(math.exp(-abs(rest-y)))
    return tuple(mix(x) for x in q)


def mass_from_log_commonality_v414(q):
    scale = max(q[0], q[1])
    t = math.exp(q[0]-scale)*(-math.expm1(min(0., q[2]-q[0])))
    f = math.exp(q[1]-scale)*(-math.expm1(min(0., q[2]-q[1])))
    u = math.exp(q[2]-scale)
    total = math.fsum((t, f, u))
    return t/total, f/total, u/total


def effective_counts_from_log_commonality_v414(q, mf, me):
    p = (q[2]-q[0])/math.log1p(-mf) if mf > 0. else 0.
    n = (q[2]-q[1])/math.log1p(-me) if me > 0. else 0.
    return max(0., p), max(0., n)
