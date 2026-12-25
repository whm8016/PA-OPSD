"""Only the bracketed history-card identifiers change. Test dynamic copy vs stale IDs."""
import re,sys,random,copy,shutil
from collections import Counter
from . import R,SRC,PRIOR,BASE,P,rows,read,dump,lines,sha,hidden,transport
from ..dk_teacher128 import card,qid
from ..tutor_harness20.design import encode,tokenizer
from ..tutor_readout20 import OFFICIAL,PINS
from ..tutor_readout20.history import REF,scope
from ..tutor_readout20.audit import verify as verify_generated

def build():
    rng=random.Random(421220)
    assert sha(OFFICIAL)==PINS[OFFICIAL]
    out=[]
    for x,off in zip(rows(P/'dev.jsonl'),rows(OFFICIAL),strict=True):
        vis=scope(x,off)['visible']
        seen={qid(x)}|{z.splitlines()[0][1:-1] for z in off['history_info']}
        old=list(dict.fromkeys(h.splitlines()[0][1:-1] for h in vis))
        new={}
        orig=x['public'];changed=copy.deepcopy(orig)
        for a in old:
            for _ in range(500):
                b=str(rng.randrange(10**(len(a)-1),10**len(a)))
                if b not in seen and b not in new.values():break
            else:raise ValueError('no unused number of matching length')
            new[a]=b
        text=changed[-1]['content']
        for k,v in new.items():
            assert text.count('['+k+']')==sum(t.startswith('['+k+']') for t in vis)
            text=text.replace('['+k+']','['+v+']')
        changed[-1]['content']=text
        for k,v in new.items():text=text.replace('['+v+']','['+k+']')
        assert text==orig[-1]['content']
        p=encode(orig);q=encode(changed)
        assert len(p)==len(q)
        assert all(a==b or (15<=a<=24 and 15<=b<=24) for a,b in zip(p,q,strict=True))
        out.append(dict(id=x['id'],prediction=x['prediction'],qid=qid(x),rename=new,
                        original=dict(public=orig,prompt=p),renamed=dict(public=changed,prompt=q)))
    assert len(out)==140
    return out

def package(job,sm):
    p=job/'payload';p.mkdir(parents=True)
    data=build()
    lines(p/'panel.jsonl',data)
    for src,dest in [(P/'code.zip','code.zip'),(SRC/'rename_gpu.py','gpu.py'),(SRC.parent/'tutor_transfer20/gpu.py','priorload.py')]:
        shutil.copyfile(src,p/dest)
    d=PRIOR/'b1_fit01';w=d/'result/adapter'
    model=dict(key='b1',project=PRIOR.name,stage=d.name,sha=sha(w/'adapter_model.safetensors'),config=sha(w/'adapter_config.json'))
    assert model['sha']==read(d/'verified.json')['student']
    cfg=dict(parent=BASE,smoke=sm,arm='b1',steps=0,model=model,seed=421220,sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/'bind.json',cfg)
    return cfg

def validate(job):
    p=job/'payload';cfg=read(p/'bind.json')
    assert all(sha(p/f)==v for f,v in cfg['sha'].items()) and rows(p/'panel.jsonl')==build()
    n=12 if cfg['smoke'] else 140
    data=rows(p/'panel.jsonl')[:n]
    done=read(job/'result/done.json')
    assert done==dict(n=n,steps=0,model=cfg['model'],api=0)
    old=rows(PRIOR/'b1_fit01/result/responses.jsonl')[:n]
    original,renamed=[rows(job/('result/'+s+'.jsonl')) for s in ('original','renamed')]
    seen=[];counts=Counter()
    for x,a,b,c in zip(data,original,renamed,old,strict=True):
        for key,y in [('original',a),('renamed',b)]:
            verify_generated(y,dict(id=x['id'],prediction=x['prediction'],public=x[key]['public']),tokenizer())
        r=x['rename']; ids=lambda v:[z for z in REF.findall(v['content']) if z!=x['qid']]
        before,after=ids(a),ids(b)
        target=r.get(before[0]) if before else None
        flags=dict(exact_replay=a==c,can_change=bool(r),eligible=bool(target),
                   copied=bool(target and after and target==after[0]),
                   different_visible=bool(target and after and target!=after[0] and after[0] in r.values()),
                   stale=bool(target and after and after[0]==before[0]),
                   other_invalid=bool(target and after and after[0]!=before[0] and after[0] not in r.values()),
                   omitted=bool(target and not after),any_invalid=any(k not in r.values() for k in after),
                   no_card_unchanged=not r and a==b)
        counts.update(flags)
        seen.append(dict(id=x['id'],mapping=r,first=before[:1],next=after[:1],flags=flags))
    assert counts['eligible']==sum(counts[k] for k in ['copied','different_visible','stale','other_invalid','omitted'])
    assert counts['no_card_unchanged']==n-counts['can_change']
    if not cfg['smoke']:
        prev=job.parent/read(job/'control.json')['smoke']
        for f in ['original','renamed']:assert rows(prev/('result/'+f+'.jsonl'))==rows(job/('result/'+f+'.jsonl'))[:12]
    lines(job/'pairs.jsonl',seen)
    dump(job/'verified.json',dict(**done,counts=dict(counts),bind=sha(p/'bind.json'),pairs=sha(job/'pairs.jsonl')))
    print(n,counts)

if __name__=='__main__':
    hidden()
    remote,batch=transport()
    for tag in sys.argv[1:]:
        assert re.fullmatch('rename(smoke|dev)[0-9]+',tag)
        job=R/tag;sm='smoke' in tag
        cfg=package(job,sm)
        if not sm:
            d=R/tag.replace('dev','smoke')
            assert read(d/'verified.json')['n']==12 and read(d/'payload/bind.json')==dict(cfg,smoke=True)
            dump(job/'control.json',dict(smoke=d.name))
        batch.run_job(R,tag,2600)
        validate(job)
