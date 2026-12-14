"""Causal decisions from the change in the step verifier's continuation log odds."""
import numpy as np


def values(logits,rule):
    z=np.asarray(logits,dtype=np.float64)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("expected one finite logit per step")
    if rule=="level":
        return z
    if rule=="drop":
        return np.diff(z,prepend=z[0])
    raise ValueError("invalid rule")


def decision(logits,rule,threshold):
    for j,v in enumerate(values(logits,rule),1):
        if v<threshold:
            return j
    return 0


def budget_threshold(minima,rate):
    if not 0<=rate<1:
        raise ValueError("alarm rate must be in [0, 1)")
    return np.sort(minima,axis=0)[int(len(minima)*rate)]
