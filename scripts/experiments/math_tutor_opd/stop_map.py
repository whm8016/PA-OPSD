"""Decode the most probable first-error position after a complete solution is submitted."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit


def finite_logits(probabilities):
    p=np.asarray(probabilities,dtype=np.float64)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("expected finite step probabilities in [0, 1]")
    eps=np.finfo(np.float64).eps
    return logit(np.clip(p,eps,1-eps))


def stop_masses(probabilities,bias=0.):
    """Return log masses for all-pass, followed by each one-based first-error position."""
    z=finite_logits(probabilities)+bias
    log_continue=-np.logaddexp(0.,-z)
    survival=np.r_[0.,np.cumsum(log_continue)]
    return np.r_[survival[-1],survival[:-1]-np.logaddexp(0.,z)]


def fit_bias(records):
    """MLE from (probabilities, one-based first error), including right-censored prefixes."""
    known=[];stops=0
    for probs,first in records:
        if type(first) is not int or first<0:
            raise ValueError("invalid first-error label")
        z=finite_logits(probs)
        observed=0<first<=len(z)
        known.append(z[:first] if observed else z)
        stops+=int(observed)
    z=np.concatenate(known)
    if not 0<stops<len(z):
        raise ValueError("a finite unregularized intercept requires stops and continues")
    continued=len(z)-stops
    bound=40+np.abs(z).max()
    b=brentq(lambda x:expit(z+x).sum()-continued,-bound,bound)
    return float(b),dict(cases=len(records),observed_steps=len(z),stops=stops,
                         score_equation_residual=float(expit(z+b).sum()-continued))
