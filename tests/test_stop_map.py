import numpy as np
from scipy.special import expit

from scripts.experiments.math_tutor_opd.stop_map import finite_logits, fit_bias, stop_masses


def test_depth_distribution_includes_surviving_the_final_step():
    p=[.8,.7,.25]
    np.testing.assert_allclose(np.exp(stop_masses(p)),[.14,.2,.24,.42])
    for value in ([0.,1.,1.,0.],[.999]*1800):
        assert abs(np.exp(stop_masses(value)).sum()-1.)<1e-12
    assert stop_masses([.5]).argmax()==0


def test_bias_is_the_sequence_mle_with_right_censoring():
    records=[([.3,.4,.2],2),([.6,.7],0),([.8],3)]
    b,diag=fit_bias(records)
    # Only the first two probabilities in the first row are observed.
    p=expit(finite_logits([.3,.4,.6,.7,.8])+b)
    assert diag["observed_steps"]==5 and diag["stops"]==1
    assert abs(p.sum()-4)<1e-10
    np.testing.assert_allclose(b,fit_bias([([.3,.4,.99],2),*records[1:]])[0])
