"""Apply a frozen 43-case preference model to controlled edits and actual generated candidates."""
from .learn import *
from .assess import mark, summary, stat, math

def db(f):
    return dict(zip(load(f/'texts.json'),np.load(f/'x.npy'),strict=True))

def run(out):
    out.mkdir()
    a=BASE/'fit01'
    r=BASE/'stats02'
    e=BASE/'edits01'
    f=BASE/'freeze01'
    l=check(a)
    assert l['analysis']==sha(Path(__file__).with_name('learn.py')) and l['proposal']==sha(BASE/'迁移约定.md')
    assert l['public']==sha(f/'lock.json') and l['n']==43
    assert check(r)['selection']==sha(f/'lock.json') and check(r)['control']==sha(e/'lock.json')
    assert sha(REV/'dev.jsonl')==check(e)['edits']
    assert check(f)['n']==140
    fit=db(a)
    test=db(e)
    dev=db(f)
    pub=read(PACK/'public.jsonl')
    rows=[prepare(z) for z in pub]
    ids={z['id']:i for i,z in enumerate(rows)}
    model=np.load(a/'model.npz')
    tq=np.stack([fit[t] for t in load(a/'train.json')['questions'].values()])
    q=np.stack([dev[z['question']] for z in rows])
    v,w,g=directions(q,model['t'],model['delta'])
    frozen=read(a/'choices.jsonl')
    old=read(r/'paired.jsonl')
    for j,(row,choice,data) in enumerate(zip(rows,frozen,old,strict=True)):
        assert row['id']==choice['id']==data['id'] and row['qid']==choice['qid']==data['qid']
        for k,s in v.items():
            vals=np.array([dev[t]@s[j] for t in row['texts']])
            assert np.allclose(vals,choice['values'][k],atol=1e-10)
            j0=pick(vals,pub[j]['texts'],range(6))
            assert j0==choice['choice'][k] and pick(vals,pub[j]['texts'],[2,3])==choice['pair'][k]
            data['source'][k]=NAMES[j0]
    write(out/'paired.jsonl',old)
    results={'scores':{k:dict(absolute=stat(old,{k:1}),delta=stat(old,{k:1,'uniform':-1}),
                             valid=sum(z['scores'][z['source'][k]] is not None for z in old),
                             same_global=sum(z['source'][k]==z['source']['global'] for z in old))
                      for k in v}}
    pairs=[]
    for z,prev in zip(read(REV/'dev.jsonl'),read(r/'edits.jsonl'),strict=True):
        j=ids[z['id']]
        assert prev['id']==z['id'] and prev['qid']==rows[j]['qid']
        diff=test[clean(z['texts'][1])]-test[clean(z['texts'][2])]
        margins={k:float(s[j]@diff) for k,s in v.items()}
        hits={k:mark(x) for k,x in margins.items()}
        hits['query']=mark(q[j]@diff)
        assert hits['query']==prev['metrics']['query']
        hits['wrong112']=float(np.mean((np.sign(tq@diff)+1)/2))
        hits['query_delta']=hits['query']-hits['wrong112']
        hits['conditional_delta']=hits['conditional']-hits['global']
        pairs.append(dict(i=j+1,qid=z['q'],margin=margins,hit=hits))
    write(out/'edits.jsonl',pairs)
    results['edits']={k:summary(pairs,[z['hit'][k] for z in pairs],
        None if k in ('wrong112','query_delta') else 0 if k=='conditional_delta' else .5) for k in pairs[0]['hit']}
    results['edits_same']=sum(z['hit']['conditional']==z['hit']['global'] for z in pairs)
    for n,how in [('two','pair'),('six','choice')]:
        panel=read(r/(n+'.jsonl'))
        for z in panel:
            c=frozen[z['i']-1]
            assert c['qid']==z['qid']
            z['labels']={int(k):lab for k,lab in z['labels'].items()}
            z['use'].update(c[how])
        results[n]=math(panel,list(panel[0]['use']))
        if n=='two':
            diff=[z for z in panel if set(z['labels'].values())=={'E','P'}]
            assert len(diff)==23
            def ok(z,k):return int(z['labels'][z['use'][k]]=='P')
            results['natural']={k:summary(diff,[ok(z,k) for z in diff],.5) for k in diff[0]['use']}
            results['natural_delta']=summary(diff,[ok(z,'conditional')-ok(z,'global') for z in diff],0)
        write(out/(n+'.jsonl'),panel)
    save(out/'results.json',results)
    lock(out,dict(transfer=sha(Path(__file__)),fit=sha(a/'lock.json'),baseline=sha(r/'lock.json')))
    print(results['edits']['conditional'],results['natural']['conditional'])

if __name__=='__main__':run(BASE/sys.argv[1])
