"""Offline cross-check against the original official question and its exact 199 observations."""
from .common import *
from ..history_retrieval420.live import cc,fields
from ..opd_evolution_research.content_deck import OFF
import sys
from collections import Counter
def run(out):
    panel=OFF/'official/inputs.jsonl'
    raw=rows(panel);requests=rows(ROOT/'rebuild01/requests.jsonl')
    observations=rows(PUBLIC)
    dump(out/'config.json',dict(entry=sha(Path(__file__)),official=sha(panel),live=sha(PUBLIC),api=0,gpu=0))
    tt=Counter();data=[]
    assert len(raw)==len(requests)==len(observations[420:])==140
    for j,(o,q,w) in enumerate(zip(raw,requests,observations[420:],strict=True),1):
        cur,h=cc.unpack(w)
        assert w['sample_id']==o['_key']==q['id']
        assert o['question_info']==cur==q['current']
        assert o['history_info']==list(h) and len(h)==199,(j,len(h))
        cutoff=fields(cur)
        assert all(fields(t)['date']<=cutoff['date'] for t in h)
        eq=[i for i,t in enumerate(h,1) if fields(t)['date']==cutoff['date']]
        same=[i for i,t in enumerate(h,1) if fields(t)['qid']==cutoff['qid']]
        tt.update(students=1,history=len(h),same_time=len(eq),with_tie=int(bool(eq)),same_problem=len(same),with_repeat=int(bool(same)))
        row=dict(i=j,id=q['id'],qid=q['qid'],same_time=eq,same_problem=same,current=cur,versions={})
        for k,a in q['versions'].items():
            pos=a['positions']
            assert len(set(pos))==len(pos) and all(1<=v<=199 for v in pos)
            assert [o['history_info'][v-1] for v in pos]==a['card']
            tie=sorted(set(pos)&set(eq));repeat=sorted(set(pos)&set(same))
            assert len(tie)==a['tied']
            row['versions'][k]=dict(positions=pos,tie=tie,repeat=repeat)
            tt[k+'_records']+=len(pos)
            tt[k+'_tied']+=len(tie)
            tt[k+'_with_tie']+=int(bool(tie))
            tt[k+'_same']+=len(repeat)
            tt[k+'_with_repeat']+=int(bool(repeat))
        data.append(row)
    save(out/'history.jsonl',data)
    dump(out/'status.json',dict(totals=tt,sha=sha(out/'history.jsonl')))
    print(dict(tt))
if __name__=='__main__':run(Path(sys.argv[1]))
