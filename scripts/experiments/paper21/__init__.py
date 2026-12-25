"""Controlled LongTutor paper transfers, Dec 20."""
from pathlib import Path
from ..tutor_loss20 import BASE, DK, O, P, PORT, UUID, read, rows, lines, dump, sha, hidden, R as PRIOR
R=O/'paper21_20261220_r1'
SRC=Path(__file__).parent
def fit_job(arm):
    jobs=[p for p in R.glob(arm+'_fit[0-9][0-9]') if (p/'verified.json').is_file()]
    assert len(jobs)==1,(arm,jobs)
    return jobs[0]
def transport():
    from ..tutor_loss20 import remote,batch
    remote.R=batch.R=R
    if not hasattr(remote,'_prior_bind'):
        remote._prior_bind=remote.bind
        remote.bind=batch.bind=lambda where=R: remote._prior_bind(where)
    return remote,batch
