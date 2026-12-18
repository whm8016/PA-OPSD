"""Evaluate the pre-existing line-level math ranker without fitting any weights."""
from .score import *
from .reader import digest

def summarize_rank(rows,k):
    groups=defaultdict(list)
    for x in rows:groups[x['q']].append(x)
    wins=[];effect=[];selected=[];prob=[]
    for _,g in groups.items():
        p=[x for x in g if x['code']=='P'];e=[x for x in g if x['code']=='E']
        if p and e:
            wins.append(np.mean([.5 if a[k]==b[k] else float(a[k]>b[k]) for a in p for b in e]))
        best=max(g,key=lambda x:x[k])
        selected.append(best['label'])
        w=[int(x is best)-1/len(g) for x in g]
        effect.append(bounds(g,w))
        prob.append([sum(x['code']==c for x in g)/len(g) for c in 'PEDU'])
    x=np.array(effect)
    n=len(groups)
    sims=x[np.random.default_rng(1217).integers(n,size=(20000,n))].mean(1)
    a=np.array(wins)
    samples=a[np.random.default_rng(1217).integers(len(a),size=(20000,len(a)))].mean(1)
    return dict(n=n,selected=selected,counts=Counter(x['code'] for x in rows if x['label'] in selected),
        random_count=dict(zip('PEDU',np.sum(prob,axis=0).tolist())),matched=len(wins),by_question=a.tolist(),
        p_beats_e=float(a.mean()),pair_ci=np.quantile(samples,[.025,.975]).tolist(),
        avg=x.mean(0).tolist(),ci=[np.quantile(sims[:,i],q,axis=0).tolist() for i,q in enumerate([.025,.975])])
def run(out):
    d=BASE/'cpu01';s=BASE/'score01'
    m=verify(d/'pack01');info=verify(d/'math01')
    cfg=load(d/'math01/config.json')
    assert verify(s)['source']==sha(BASE/'labels01/done.json')
    assert m['source']==sha(BASE/'pack01/done.json') and m['plan']==sha(BASE/'读出约定.md')
    assert info['key']==cfg['key']==load(GATE/'math_inputs02/math01/config.json')['key']
    assert cfg['data']==sha(d/'pack01/done.json') and cfg['api']==cfg['updates']==0
    assert cfg['code']==sha(Path(__file__).parents[1]/'dual_transfer/readout.py')
    inputs=read(d/'pack01/drafts.jsonl')
    scores=read(d/'math01/rows.jsonl')
    assert inputs[0]['j']==-1 and len(inputs)==len(scores)==info['n']==112
    assert [x['value'] for x in load(d/'math01/probe.json')['first']]==[x['value'] for x in scores[:7]]
    vals={}
    for x,y in zip(inputs[1:],scores[1:],strict=True):
        assert (x['j'],x['i'],x['digest'])==(y['j'],y['i'],y['digest']) and x['digest']==digest(x['text'])
        z=y['logits']
        assert y['value']==z[-1] and len(z)==len(y['idx'])==sum(bool(a.strip()) for a in x['text'].splitlines())
        assert all(y['tokens'][j]==198 for j in y['idx']) and y['idx'][-1]==len(y['tokens'])-1
        vals[str(x['j']+1)+'abc'[x['i']]]=dict(last=z[-1],low=min(z),mean=float(np.mean(z)),text_key=key(x['text']))
    rows=read(s/'rows.jsonl')
    assert len(vals)==len(rows)==111
    for row in rows:
        v=vals[row['label']]
        assert v['text_key']==row['digest']
        row.update(v)
    report={k:summarize_rank(rows,k) for k in ('last','low','mean')}
    for k,v in report.items():
        assert v['matched']==9 and v['n']==38
        print(k,v['p_beats_e'],v['counts'],np.array(v['avg'])[:,4],np.array(v['ci'])[:,4])
    out.mkdir()
    save(out/'summary.json',report)
    write(out/'rows.jsonl',rows)
    save(out/'done.json',dict(code=sha(Path(__file__)),source=sha(s/'done.json'),run=sha(d/'math01/done.json'),
         api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
