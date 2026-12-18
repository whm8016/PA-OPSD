"""Local public features. No reference text or labels in this package."""
from ..harness.experiment import data,src,root,inputs,lines,dump,packet,archive
from ..harness.paired_fit import design
from .changes import changes
from pathlib import Path
import sys,numpy as np
BASE=root/'tutor_distance_20261217_r1'
def run(out):
    out.mkdir()
    rows,raw=inputs()
    for i,j in [(0,420),(0,560),(420,560)]:
        assert not any(data.overlaps(raw[i:i+(420 if i==0 else 140)],raw[j:j+140]).values())
    records=[]
    for i,(r,x) in enumerate(zip(rows,raw,strict=True)):
        pub=dict(sample_id=x['sample_id'],messages=x['messages'][:2])
        cur,h=packet.tb.cc.unpack(pub)
        assert len(h)==199 and pub['sample_id']==r['id']
        a,b=changes(cur,h)
        assert set(sum(b.values(),[]))=={u['pos'] for u in r['pool'] if u['x'][3]}
        text,hist,core,_,_=design(r,pub)
        records.append(dict(id=r['id'],q=r['qid'],text=text,hist=hist.tolist(),core=core.tolist(),
                            changes=a,positions=b))
        if i%100==0:print(i)
    lines(out/'public.jsonl',records)
    dump(out/'done.json',dict(api=0,code=data.digest(Path(__file__)),features=data.digest(Path(__file__).with_name('changes.py')),
        source=data.digest(archive/'public.jsonl'),plan=data.digest(BASE/'预案.md'),output=data.digest(out/'public.jsonl')))
if __name__=='__main__':run(BASE/sys.argv[1])
