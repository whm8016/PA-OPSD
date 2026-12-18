"""Matched placebo: remove exactly one of the other three terms in this update."""
from .bank import *
from statistics import mean
def run(o):
    o.mkdir();b=o.parent
    z=rows(b/'coverage01/rows.jsonl');labels=rows(B/'impact02/labeled.jsonl')
    q={r['i']:facts(r)[0] for r in rows(B/'drop01_in/train.jsonl')}
    by={(r['tag'],r['i']):r for r in z}
    lab={(r['name'],r['i']):r for r in labels}
    out=[]
    for r in z:
        if r['tag']!='full':continue
        i=r['i']
        group=[v['i'] for v in z if v['tag']=='full' and v['step']==r['step']]
        assert len(group)==4 and len({q[j] for j in group})==4
        for j in group:
            tag='omit'+str(j);x=by[tag,i]
            assert x['pre']==r['pre'] and x['hint']==r['hint'] and x['active']==(j!=i)
            assert lab[tag,i]['text']==x['generated'] and lab['full',i]['text']==r['generated']
            a=dict(i=i,omit=j,step=x['step'],own=i==j,change=x['post']-r['post'],count=x['length'],
                   held_label=lab[tag,i]['code'],held_ok=lab[tag,i]['code']=='ok',full_ok=lab['full',i]['code']=='ok')
            add(o/'cells.jsonl',a);out.append(a)
    stats=[]
    for row in out:
        if not row['own']:continue
        others=[r for r in out if r['i']==row['i'] and not r['own']]
        v=[r['change'] for r in others]
        stat=dict(i=row['i'],self_gap=row['change'],other_gap=mean(v),maximum=max(v),exceeds=row['change']>max(v),
            self_omit_ok=row['held_ok'],placebo_ok=sum(t['held_ok'] for t in others),full=row['full_ok'])
        stats.append(stat);add(o/'per_student.jsonl',stat)
    assert len(stats)==8 and len(out)==32
    agg=dict(n=8,exceeds=sum(r['exceeds'] for r in stats),own=mean(r['self_gap'] for r in stats),
        placebo=mean(r['other_gap'] for r in stats),exclude_self=sum(r['self_omit_ok'] for r in stats),
        exclude_control=sum(r['placebo_ok'] for r in stats),full=sum(r['full'] for r in stats))
    write(o/'matched.json',agg)
    print(agg)
if __name__=='__main__':run(Path(sys.argv[1]))
