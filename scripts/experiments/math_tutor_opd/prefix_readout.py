"""Read frozen per-step logits using only available steps and determine the first stop."""
import numpy as np
from scipy.special import expit


def public_probabilities(logits, relative):
    z=np.asarray(logits,dtype=np.float64)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("expected finite logits for one nonempty solution")
    if relative:
        prior_mean=np.cumsum(z[:-1])/np.arange(1,len(z))
        z=z.copy()
        z[1:]-=.5*prior_mean
    return expit(z)


def first_stop(probabilities, threshold):
    lower=np.flatnonzero(np.asarray(probabilities)<threshold)
    return int(lower[0])+1 if len(lower) else 0
