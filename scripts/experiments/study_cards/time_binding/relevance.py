"""Post hoc card-level limits. No tuning or new predictions on deployment."""
from .compare import *
from ...diagnoser_evidence.evidence import fields
from collections import Counter
from itertools import combinations
RULES=['front','success','overlap','both']
def examine(x,a):
    cur,c,_=split(x)
    cid,good,bad=facts(x)
    current=fields(cur)['concepts']
    old=[fields(t) for t in c[H] if q(t)!=cid]
    assert all(t['date']<fields(cur)['date'] for t in old)
    ids=list(dict.fromkeys(t['qid'] for t in old))
    overlap={k:max([len(set(current[1:])&set(t['concepts'][1:])) for t in old if t['qid']==k]) for k in ids}
    leaf={t['qid'] for t in old if t['concepts'] and current and current[-1]==t['concepts'][-1]}
    both={k for k in good if overlap[k]>0}
    def choose(group):return max(group,key=overlap.get,default=None)
    succ=[k for k in ids if k in good]
    rules=dict(front=next(iter(ids),None),success=next(iter(succ),None),overlap=choose(ids),both=choose(succ))
    def calc(first):
        return dict(first=first,good=first in good,bad=first in bad,leaf=first in leaf,
            linked=bool(overlap.get(first,0)),joint=first in both,match=first in a['refs'] and first in ids,
            weak=first in good and first not in both)
    refs=set(a['refs'])&set(ids)
    return dict(available=bool(refs),ref_good=bool(refs&good),ref_linked=any(overlap[k] for k in refs),
        ref_both=bool(both&refs),possible=bool(both),any_overlap=any(overlap.values()),current=current,shared_counts=overlap,
        labels={t['qid']:t['concepts'] for t in old},**{k:calc(v) for k,v in rules.items()}),calc

def run(out,folder):
    out.mkdir()
    dev=read(BASE/'full_panel01/dev.jsonl')
    verify(BASE/'selection_base01')
    ref=read(BASE/'selection_base01/paired.jsonl')
    rows=[]
    arms=[] if folder=='limits' else list(ARMS)
    if arms:
        f=BASE/folder
        assert load(f/'verified.json')['hashes']['paired.jsonl']==sha(f/'paired.jsonl')
        actual=read(f/'paired.jsonl')
    for j,(x,a) in enumerate(zip(dev,ref,strict=True)):
        assert x['id']==a['id']
        row,calc=examine(x,a)
        for k in arms:
            assert actual[j]['id']==x['id']
            row[k]=calc(actual[j][k]['first'])
            assert row[k]['good']==actual[j][k]['hit']
        rows.append(dict(number=j+1,id=x['id'],q=x['q'],ref=a['refs'],**row))
    write(out/'paired.jsonl',rows)
    result={}
    for group,s in [('all',rows),('ref',[x for x in rows if x['ref']]),('visible',[x for x in rows if x['available']]),('possible',[x for x in rows if x['possible']])]:
        t={k:sum(r[k] for r in s) for k in ('available','ref_good','ref_linked','ref_both','possible','any_overlap')}
        t['n']=len(s)
        for model in RULES+arms:
            t[model]={k:sum(r[model][k] for r in s) for k in ['good','bad','leaf','linked','joint','match','weak']}
        t['paired']={v+'-'+u:{k:describe([r[v][k]-r[u][k] for r in s],[r['q'] for r in s]) for k in ('good','joint','linked','match')} for u,v in combinations(arms,2)}
        result[group]=t
        if group in ('all','visible'):
            print(group,len(s),t['possible'],t['any_overlap'],t['ref_good'],t['ref_both'],{a:[t[a][k] for k in ('good','linked','joint','match')] for a in RULES+arms})
    save(out/'summary.json',result)
    save(out/'done.json',dict(api=0,source=folder,code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
