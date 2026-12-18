"""Only read old official receipts after freezing methods on the authenticated texts."""
from .choose import *
from ..lesson_rank.evaluate import bind
from ..harness.cross_scores import KEYS,stat,vector,exact,bounds
from ...tutor_replay.joint_eval import paired

def rates(z):
    return dict(n=len(z),orig=rate(z[:,0]),word=rate(z[:,1]),both=int((z.min(1)>0).sum()),
                ties=int((z==0).sum()))

def freeze(key):
    a,b=('freeze01','extra_dev01') if key=='dev' else ('edit01','extra_edit01')
    left=verify(BASE/a);right=verify(BASE/b)
    assert right['primary']==sha(BASE/a/'done.json') and right['model']==sha(BASE/'extra01/done.json')
    assert right['code']==sha(Path(__file__).with_name('source.py'))
    assert left['fit']==sha(BASE/'fit01/done.json') and left['code']==sha(Path(__file__).with_name('choose.py'))
    assert left['features']==sha(BASE/'encode01'/key/'done.json') and left['key']==key
    assert left['input']==sha(PACK/'public.jsonl' if key=='dev' else REV/'dev.jsonl')
    out=[]
    for r,z in zip(read(BASE/a/'choices.jsonl'),read(BASE/b/'choices.jsonl'),strict=True):
        assert r['id']==z['id'] and not set(r['score'])&set(z['score'])
        r['score'].update(z['score'])
        if key=='dev':r['choice'].update(z['choice'])
        out.append(r)
    return out

def contrast(rows,key,other):
    coef={key:1,other:-1}
    assert key!=other
    valid=[r for r in rows if all(r['scores'][r['source'][s]] is not None for s in coef)]
    changed=[r for r in rows if r['source'][key]!=r['source'][other]]
    both=[r for r in valid if r['source'][key]!=r['source'][other]]
    return dict(full=stat(rows,coef),both=stat(valid,coef),changed=stat(changed,coef),changed_both=stat(both,coef),
                noimage=stat([r for r in rows if r['noimage']],coef))

def expected(rows,choices):
    intervals=[]
    for r,z in zip(rows,choices,strict=True):
        vals=[bounds(r,{'main':1,NAMES[i]:-1}) for i in z['eligible']]
        intervals.append(np.asarray(vals).mean(axis=0))
    z=np.array(intervals)[:,:,4]
    return dict(delta=z.mean(0).tolist(),low=paired([r['qid'] for r in rows],z[:,0]),
                high=paired([r['qid'] for r in rows],z[:,1]))

def run(out):
    out.mkdir()
    locks={k:sha(BASE/k/'done.json') for k in ('fit01','freeze01','extra01','extra_dev01','edit01','extra_edit01','encode01')}
    assert all(verify(BASE/k) for k in locks)
    pub=read(PACK/'public.jsonl')
    edits=freeze('edit')
    chosen=freeze('dev')
    editstats={k:rates(differences(np.array([r['score'][k] for r in edits]).flatten())) for k in edits[0]['score']}
    assert len(chosen)==len(pub)==140 and len(edits)==38
    methods=list(chosen[0]['choice'])
    assert not set(methods)&set(NAMES)
    # Reconfirm every selected draft before opening past scores.
    for r,z in zip(chosen,pub,strict=True):
        assert z['id']==r['id'] and r['qid']==extract(z['public'])[0]
        allowed,flags,image=eligible(z['public'],z['texts'])
        assert flags==r['flags'] and allowed==r['eligible'] and image==r['image']
        assert r['selected']==z['texts'][r['choice']['main']]
        for k,s in r['score'].items():assert r['choice'][k]==pick(s,z['texts'],allowed)
        assert r['choice']['all']==pick(r['score']['main'],z['texts'],range(6))
        assert r['choice']['noimage']==(0 if image else r['choice']['all'])
        assert r['choice']['parent']==0
    cache,receipts=bind(pub,load(PACK/'manifest.json'))
    lab=BASE.parent/'plan_bridge_20261216_r1/final_math01/labels.json'
    labels={z['i']:z for z in load(lab)}
    group=BASE.parent/'math_content_20261216_r1/panel01/responses.jsonl'
    subset={}
    for z in read(group):
        if z['arm'] not in NAMES:continue
        i=z['i']-1;j=NAMES.index(z['arm'])
        assert pub[i]['id']==z['id'] and pub[i]['texts'][j]==z['text']
        subset.setdefault(i,{})[j]=z['flag']
    assert len(subset)==36 and all(len(v)==6 for v in subset.values())
    records=[];pairs=[]
    for i,(r,v) in enumerate(zip(chosen,pub,strict=True)):
        rec=dict(id=r['id'],qid=r['qid'],noimage=not r['image'],
                 source={k:NAMES[j] for k,j in r['choice'].items()}|{k:k for k in NAMES},
                 scores={k:c.get(r['id']) for k,c in cache.items()})
        assert (i in labels)==rec['noimage']
        if i in labels:
            t=labels[i];tags=[]
            assert t['q']==r['qid']
            for pos,name in [(2,'oldjoint314'),(3,'oldsft314')]:
                m=t['arms'][name]
                assert digest(v['texts'][pos])==m['hash']
                tags.append(m['label'])
            if set(tags)=={'P','E'}:
                sign=1 if tags[0]=='P' else -1
                pairs.append(dict(j=i,qid=t['q'],tags=tags,margin={k:(x[2]-x[3])*sign for k,x in r['score'].items()}))
        records.append(rec)
    assert len(pairs)==23
    write(out/'paired.jsonl',records)
    write(out/'natural_pairs.jsonl',pairs)
    result=dict(arms={},diff={},edits=editstats,natural={},six={},keys=KEYS,expected=expected(records,chosen))
    for k in pairs[0]['margin']:
        s=np.array([p['margin'][k] for p in pairs])
        result['natural'][k]=dict(hits=rate(s)*len(s),ties=int((s==0).sum()),
                               interval=paired([p['qid'] for p in pairs],(s>0)+.5*(s==0)))
    for k in methods:
        entry=stat(records,{k:1})
        entry['valid']=sum(r['scores'][r['source'][k]] is not None for r in records)
        entry['arm_counts']=dict(Counter(r['source'][k] for r in records))
        entry['refs_equal']=sum(t['flags'][0]['refs']==t['flags'][t['choice'][k]]['refs'] for t in chosen)
        entry['citation']={f:sum(t['flags'][t['choice'][k]][f] for t in chosen) for f in ['outside','hit','safe','silent']}
        result['arms'][k]=entry
        result['six'][k]=dict(Counter(label[chosen[i]['choice'][k]] for i,label in subset.items()))
        if k!='parent':result['diff'][k]=contrast(records,k,'parent')
        if k!='main':result['diff']['main-'+k]=contrast(records,'main',k)
        print(k,entry['valid'],np.round(np.array(entry['bounds'])[:,4],4).tolist(),entry['refs_equal'])
    save(out/'results.json',result)
    save(out/'proof.json',dict(locks=locks,labels=sha(lab),group=sha(group),receipts=receipts))
    save(out/'done.json',dict(code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
