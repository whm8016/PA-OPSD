"""Validate the blinded Codex notes before combining them with the model outputs."""
from .v3_input import Path,sys,get,many,write,save,sha,re,csv
import collections
def review(out,blind,source):
    notes=source/'review.txt'
    forms=many(blind/'review.jsonl')
    assert sha(blind/'review.jsonl')==get(blind/'status.json')['hashes']['review.jsonl']
    rows=[]
    for line,x in zip(notes.read_text(encoding="utf-8").strip().splitlines(),forms,strict=True):
        i,ca,ta,cb,tb=line.split()
        assert int(i)==x['i']
        events={t['pos']:t['text'] for t in x['events']}
        for slot,c,t in [('A',ca,ta),('B',cb,tb)]:
            assert re.fullmatch(r'[SCIXUN][GTU][PEU][NLU][YNQ](\d+(,\d+)*)?',c),line
            h,l,m,k,n=c[:5]
            p=[int(v) for v in c[5:].split(',') if v]
            assert len(set(p))==len(p) and set(p)<=events.keys(),line
            assert bool(p)==(h!='N') and len(t)>=8,line
            rows.append(dict(i=int(i),slot=slot,h=h,link=l,m=m,leak=k,step=n,positions=p,note=t,reply=x[slot],
                             current=x['current'],evidence=[events[v] for v in p]))
    assert len(rows)==280
    write(out/'review.jsonl',rows)
    save(out/'status.json',dict(source=sha(notes),forms=sha(blind/'review.jsonl'),code=sha(Path(__file__)),reviewer='Codex',
       rows=sha(out/'review.jsonl'),n=len(rows),tallies={k:collections.Counter(x[k] for x in rows) for k in ('h','m','leak','link','step')}))
    print(get(out/'status.json')['tallies'])
if __name__=='__main__':
    d=Path(sys.argv[1]);review(d,d.parent/sys.argv[2],d.parent/sys.argv[3])
