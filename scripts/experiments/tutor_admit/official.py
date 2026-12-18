"""Call the pinned upstream Content function. No custom JSON repair or language-model diagnosis."""
from .probe import *
from .dk import connect,main,now,P
from ..tutor_lineage.check import receipt
from ..tutor_claim.audit import verify_output
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading,time,hashlib
BUNDLE=PRE.parent/'longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle'
PIN='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
DIMS=['history_score','strategy_score','coherence_score','comprehension_score']
def upstream():
    sys.path.insert(0,str(BUNDLE.resolve()/'upstream'))
    import compute_ai_tutor_eval_metrics as g,openai_helper
    assert digest(g.__file__)=='44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a'
    manifest=read(BUNDLE/'manifest.json')
    assert manifest['upstream_commit']==PIN
    gold={v['_key']:v['content'] for v in rows(BUNDLE/'gold.jsonl')}
    assert gold=={x['sample_id']:x['target']['content'] for x in rows(PRE.parent/'gold_evidence_first/inputs_v1/dev_references.jsonl')}
    assert len(gold)==140 and set(gold)==set(manifest['ids'])
    return g,openai_helper,gold
def original(b):
    d=receipt(PRE/'fit01')
    assert read(d/'live3_receipt.json')['sha']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    c=read(d/'config.json')
    assert c['generation_batch']==16 and c['dev']==192 and c['seed']==1216 and c['base']==read(b/'fit02/result/config.json')['base']
    return d/'live3_dev.jsonl'
def cases(o,stage):
    b=o.parent;g,h,gold=upstream()
    ds=rows(PRE/'panel01/dev.jsonl');tok=Tokenizer.from_file(str(TOK))
    assert len(ds)==140 and set(x['id'] for x in ds)==set(gold)
    assert digest(PRE/'panel01/dev.jsonl')==read(PRE/'panel01/manifest.json')['files']['dev.jsonl']
    if stage=='parent':paths={'parent':original(b)}
    elif stage=='trajectory':
        ds=ds[:16];paths={}
        for r in [1,2]:
            step='cycle%02d'%r
            assert read(b/('audit_'+step)/'ok.json')['passed']
            manifest=read(b/(step+'_in')/'manifest.json')
            assert manifest['round']==r and manifest['dev_n']==16
            for arm in manifest['arms']:
                paths[arm+str(r)]=b/step/'result'/(arm+'_dev.jsonl')
    else:
        assert read(b/('audit_'+stage)/'ok.json')['passed']
        assert read(b/(stage+'_in')/'manifest.json')['round']==3
        paths={a:b/stage/'result'/(a+'_dev.jsonl') for a in ['live','fixed','once','perm']}
    o.mkdir();unique={};links=[]
    for name,f in paths.items():
        for t,v in zip(ds,rows(f),strict=True):
            verify_output(t,v,tok,192)
            key=hashlib.sha256((t['id']+'|'+v['content']).encode()).hexdigest()
            unique[key]=dict(key=key,id=t['id'],text=v['content'])
            links.append(dict(key=key,id=t['id'],name=name,q=facts(t)[0],i=t['i'],n=len(v['tokens'])))
    xs=list(unique.values());random.Random(121712).shuffle(xs)
    for x in xs:add(o/'bank.jsonl',x)
    for x in links:add(o/'links.jsonl',x)
    m=dict(stage=stage,upstream=PIN,scorer=digest(g.__file__),gold=digest(BUNDLE/'gold.jsonl'),bank=digest(o/'bank.jsonl'),
           links=digest(o/'links.jsonl'),n=len(links),unique=len(xs),inputs={str(f):digest(f) for f in paths.values()})
    write(o/'verified.json',m);print(m['n'],m['unique'],m['bank'])
def grade(o,source,*reuse):
    b=o.parent;s=b/source;g,h,gold=upstream()
    meta=read(s/'verified.json')
    assert meta['upstream']==PIN and meta['gold']==digest(BUNDLE/'gold.jsonl') and meta['bank']==digest(s/'bank.jsonl')
    assert all(digest(f)==v for f,v in meta['inputs'].items())
    data=rows(s/'bank.jsonl');assert len(data)==meta['unique']
    o.mkdir();(o/'records').mkdir()
    cfg=g.GradeConfig(P.model,0,4000,1,False)
    saved={}
    for tag in reuse:
        path=b/tag;v=read(path/'config.json')
        assert v['model']==P.model and v['endpoint']==P.url and v['gold']==meta['gold'] and v['scorer']==meta['scorer'] and v['limit']==4000
        assert digest(path/'scores.jsonl')==read(path/'done.json')['sha']
        for y in rows(path/'scores.jsonl'):
            if y['ok']:saved[y['key']]=dict(y,reuse=tag)
    cfglog=dict(start=now(),model=P.model,endpoint=P.url,temperature=0,thinking_requested='disabled',limit=4000,
        workers=2,reuse=list(reuse),source=source,wrapper=digest(__file__),**meta)
    write(o/'config.json',cfglog)
    client=connect();lock=threading.Lock();tls=threading.local()
    def metered(**kwargs):
        assert kwargs['model']==P.model
        kwargs['max_tokens']=kwargs.pop('max_completion_tokens')
        assert kwargs['max_tokens']==4000
        ev=dict(key=tls.key,start=now(),attempt=tls.attempt)
        with lock:add(o/'attempts.jsonl',ev)
        try:
            res=client.chat.completions.create(**kwargs,extra_body={'thinking':{'type':'disabled'}})
            ev.update(model=res.model,usage=res.usage.model_dump() if res.usage else None,request_id=res.id,stop=res.choices[0].finish_reason)
            write(o/'records'/(tls.key+'_'+str(tls.attempt)+'.json'),dict(ev,content=res.choices[0].message.content))
            assert res.model==P.model
            return res
        except Exception as error:
            ev.update(error=type(error).__name__,status=getattr(error,'status_code',None))
            raise RuntimeError(type(error).__name__) from None
        finally:
            with lock:add(o/'calls.jsonl',dict(ev,end=now()))
    gateway=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=metered)))
    h._get_openai_client=lambda *_:gateway
    def task(x):
        tls.key=x['key']
        if tls.key in saved:return saved[tls.key]
        for k in range(1,4):
            tls.attempt=k
            try:
                score,reason,err=g._grade_content_with_gpt(cfg,g._norm_text(x['text']),g._norm_text(gold[x['id']]))
                if score is not None and not err:
                    return dict(id=x['id'],key=tls.key,ok=True,content_scores=score,reason=reason,attempt=k)
                problem='upstream_check'
            except Exception as er:problem=type(er).__name__
            with lock:add(o/'failures.jsonl',dict(key=tls.key,attempt=k,error=problem))
            if k<3:time.sleep(20*k)
        return dict(id=x['id'],key=tls.key,ok=False)
    initial=next((x for x in data if x['key'] not in saved),data[0])
    y=task(initial);add(o/'scores.jsonl',y);assert y['ok'],'failed initial call'
    print('first success',flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,y in enumerate(pool.map(task,[x for x in data if x!=initial]),2):
            add(o/'scores.jsonl',y)
            if j%5==0:print(now(),j,'/',len(data),flush=True)
    logs=rows(o/'calls.jsonl') if (o/'calls.jsonl').exists() else []
    assert len(logs)==(len(rows(o/'attempts.jsonl')) if logs else 0)
    vals=rows(o/'scores.jsonl')
    assert len(vals)==len(data) and {t['key'] for t in vals}=={x['key'] for x in data}
    result=dict(end=now(),calls=len(logs),reused=sum('reuse' in y for y in vals),failed=sum(not y['ok'] for y in vals),
        usage={k:sum((x.get('usage') or {}).get(k,0) for x in logs) for k in ['prompt_tokens','completion_tokens','total_tokens']},
        unmetered=sum(not x.get('usage') for x in logs),sha=digest(o/'scores.jsonl'))
    write(o/'done.json',result);print(result)
def run(o,op,*args):{'cases':cases,'grade':grade}[op](o,*args)
if __name__=='__main__':main(run)
