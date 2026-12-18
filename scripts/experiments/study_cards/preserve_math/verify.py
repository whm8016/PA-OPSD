"""Recount paired gains from the raw texts and assess sensitivity to ambiguous labels."""
from .compare import *
from collections import Counter
def run(out):
    out.mkdir()
    checked(BASE/'results01')
    checked(BASE/'compare01')
    a=read(BASE/'results01/stats.json')
    v=read(BASE/'audit_fit01/verified.json')
    o=BASE/v['stage']/'result'
    assert v['done']==digest(o/'done.json')
    old=rows(SOURCE/'results01/paired.jsonl')
    pool={x['id']:x for x in rows(PIV/'overall01/combined.jsonl')}
    raw=[rows(SOURCE/'fit01/result/u16.jsonl')]+[rows(o/(arm+'_dev.jsonl')) for arm in ARMS[1:]]
    table={}
    for x,y,t in zip(rows(BASE/'compare01/blind.jsonl'),rows(BASE/'compare01/links.jsonl'),read(BASE/'marks.json')['scores'],strict=True):
        assert x['key']==y['key']==t['key'] and x['sha']==sha(x['text'])
        table[y['number'],x['text']]=t['code']
    transitions=Counter()
    n=0
    labels=Counter()
    ids=set()
    for i,(x,prior,mark,*obs) in enumerate(zip(rows(BASE/'panel01/dev.jsonl'),old,rows(BASE/'results01/paired.jsonl'),*raw,strict=True),1):
        assert x['id']==prior['id']==mark['id'] and x['q']==mark['q']
        eligible='image_' not in split(x)[0]
        assert mark['math']==eligible
        known=defaultdict(set)
        if eligible:
            n+=1
            for k in ['u4','t4','u16','t16']:known[prior[k]['text']].add(prior[k]['code'])
            for k in ['uniform','vocab','binary']:
                row=pool[x['id']][k]
                known[row['text']].add(row['mark'])
        profile=[]
        for k,z in zip(ARMS,obs,strict=True):
            text=z['content']
            assert x['id']==z['id'] and text==mark[k]['text'] and x['prompt']==z['prompt']
            assert mark[k]['safe']==status(x,text)['safe']
            if eligible:
                if text in known:
                    code,=known[text]
                else:
                    code=table[i,text]
                    ids.add((i,text))
                assert code==mark[k]['code'] and (code=='P')==mark[k]['valid']
                labels[k,code]+=1
                profile.append(code)
        if eligible:
            s=''.join(profile)
            transitions[s]+=1
            add(out/'individual.jsonl',dict(number=i,q=x['q'],profile=s))
    assert i==140 and n==86 and ids==set(table)
    for k in ARMS:
        assert all(labels[k,c]==a['codes'][k].get(c,0) for c in 'PEDU')
    checks={}
    for i,j in [(1,2),(0,1),(0,2)]:
        name=ARMS[i]+'_'+ARMS[j]
        z=a['text'][name]
        count=lambda p:sum(v for k,v in transitions.items() if p(k[i],k[j]))
        assert count(lambda u,v:u!='P' and v=='P')==len(z['gains'])
        assert count(lambda u,v:u=='P' and v!='P')==len(z['losses'])
        delta=labels[ARMS[j],'P']-labels[ARMS[i],'P']
        independent=[delta-labels[ARMS[i],'U'],delta+labels[ARMS[j],'U']]
        checks[name]=dict(delta=delta,strict_gains=count(lambda u,v:u=='E' and v=='P'),
            strict_losses=count(lambda u,v:u=='P' and v=='E'),uncertain_bounds=independent)
    print(checks)
    write(out/'stats.json',dict(patterns=transitions,checks=checks,n=n,unique_new=len(ids)))
    write(out/'done.json',dict(api=0,code=digest(__file__),source=digest(BASE/'results01/done.json'),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
