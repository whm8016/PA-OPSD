"""Descriptive sensitivity only, after seeing the main score. Keep all original denominators."""
from .evaluate import *
from .audit import delta,grade

def sensitivity(out):
    out.mkdir()
    d=BASE/'score01'
    verify(d)
    rows=read(d/'paired.jsonl')
    change=[]
    for j,r in enumerate(rows):
        i=r['multi'][0]['choices']['dual']
        if i:
            change.append(dict(j=j+1,qid=r['qid'],arm=NAMES[i],diff=delta(r,i,0),
                           old=grade(r['scores'][NAMES[0]]),new=grade(r['scores'][NAMES[i]])))
    assert len(change)==41
    write(out/'switches.jsonl',change)
    by=[]
    for q in sorted({r['qid'] for r in rows}):
        n=sum(r['qid']==q for r in rows)
        edits=[r for r in change if q==r['qid']]
        exc=[r['diff'] for r in change if q!=r['qid']]
        by.append(dict(qid=q,n=n,switched=len(edits),sum=np.sum([r['diff'] for r in edits] or [[0,0]],axis=0).tolist(),
                       omitted=(np.sum(exc,axis=0)/(140-n)).tolist()))
    write(out/'questions.jsonl',by)
    removed=sorted(by,key=lambda t:-t['sum'][0])
    trace=[]
    for n in (0,1,2,3,5):
        ys=removed[n:]
        trace.append(dict(remove=[r['qid'] for r in removed[:n]],n=sum(r['n'] for r in ys),
                   bounds=(np.sum([r['sum'] for r in ys],axis=0)/sum(r['n'] for r in ys)).tolist()))
    # Analyze the effect of candidate count by exhaustively averaging all subsets.
    # For ties, distribute mass equally among the top candidates.
    pure=[r for r in rows if not r['image']]
    sizes={}
    for n in range(2,7):
        sets=list(combinations(range(6),n))
        vals={a:[] for a in ('math','ped','math_ped','vs_parent_math','vs_parent_ped')}
        for r in pure:
            co={}
            for a in ('math','ped'):
                w=np.zeros(6)
                for subset in sets:
                    mx=max(r[a][i] for i in subset)
                    pick=[i for i in subset if r[a][i]==mx]
                    w[pick]+=1/len(pick)/len(sets)
                co[a]=w
                vals[a].append(ranges(r,w-1/6))
                base=w.copy();base[0]-=1
                vals['vs_parent_'+a].append(ranges(r,base))
            vals['math_ped'].append(ranges(r,co['math']-co['ped']))
        sizes[n]={k:interval(pure,v) for k,v in vals.items()}
    baseline=load(d/'results.json')
    for key in ('math','ped'):
        assert np.allclose(sizes[2][key]['bounds'],baseline['pairs']['any_all'][key]['bounds'])
    means=np.mean([np.array(r['sum'])/r['n'] for r in by],axis=0)
    assert np.allclose(means,np.array(baseline['primary']['dual']['full']['equal_q'])[:,4])
    totals=[(t['sum'][0]>0,t['sum'][1]<0,t['sum']==[0,0]) for t in by]
    summary=dict(questions=len(by),directions=np.sum(totals,axis=0).tolist(),
                 equal_question=means.tolist(),leave_one_min=np.min([r['omitted'] for r in by],axis=0).tolist(),
                 leave_one_max=np.max([r['omitted'] for r in by],axis=0).tolist(),remove_largest=trace,sizes=sizes)
    save(out/'results.json',summary)
    save(out/'done.json',dict(source=sha(d/'done.json'),code=sha(Path(__file__)),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
    print(summary['directions'],trace)
if __name__=='__main__':
    assert __debug__
    sensitivity(BASE/sys.argv[1])
