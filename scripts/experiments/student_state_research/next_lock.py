"""No feedback read. Freeze the immediate next timestamp (including retries), report tied batches."""
from common import *
from precise import Precise
from itertools import groupby
from collections import Counter,defaultdict
def run(out):
    p=Precise(labels=False)
    sign(out,[p.lock/'people.jsonl',p.lock/'events.jsonl',p.lock/'folds.jsonl',DOC/'迁移与换队列约定.md'])
    # Only the 199 historical rows are candidates. No terminal selected error is a target.
    eval0=(p.i<p.n)&(p.month>=np.datetime64(MONTHS[0],'M').astype(int))&(p.month<=np.datetime64(MONTHS[-1],'M').astype(int))
    pri=np.zeros(p.N,np.int32);prev=np.full(p.N,-1,np.int32);valid=np.zeros(p.N,bool);single=np.zeros(p.N,bool)
    size=np.zeros(p.N,np.int32);last=np.full(p.N,-1,np.int32)
    for u in range(1,701):
        g=p.i[(u-1)*199:u*199];recent=defaultdict(list);j=-1
        for stamp,events in groupby(g,key=p.t.__getitem__):
            group=list(events)
            for i in group:
                prev[i]=j;size[i]=len(group)
                if recent[p.q[i]]:
                    pri[i]=len(recent[p.q[i]])
                    last[i]=recent[p.q[i]][-1]
            for i in group:recent[p.q[i]].append(i)
            j=group[-1]
    valid=(prev>=0)&(p.i<p.n);single=valid&(size==1)
    assert np.all(p.t[prev[valid]]<p.t[valid])
    assert np.all((pri[single]==0)==p.observed[single])
    assert not p.current[single].any() and p.y is None
    stats={}
    for sp,sel in [('train',p.u<=420),('stage',(p.u>420)&(p.u<=560)),('dev',p.u>560)]:
        all_=sel&eval0;go=all_&single
        stats[sp]=dict(candidates=int(all_.sum()),with_prior=int((all_&valid).sum()),ties=int((all_&valid&~single).sum()),
                       tied_batches=len(set(p.batches[all_&valid&~single])),single=int(go.sum()),new=int((go&p.observed).sum()),
                       repeated=int((go&~p.observed).sum()),people=len(set(p.u[go])),repeat_people=len(set(p.u[go&~p.observed])))
    np.savez_compressed(out/'factors.npz',prior_count=pri,last=last,previous_batch_last=prev,eligible=single,evaluate=eval0&single,size=size)
    lines(out/'samples.jsonl',(dict(i=i,u=p.u[i],q=p.q[i],cutoff_ms=int(round(p.t[i]*1000)),previous_i=prev[i],previous_q_i=last[i],
               n_prior=pri[i],eval=eval0[i]) for i in p.i[single]))
    save(out/'summary.json',stats);print(stats)
