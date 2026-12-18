"""Trace actual training supervision, optimizer steps and independent readout."""
from .train_panel import *
from statistics import mean
from collections import Counter
def summarize(o):
    b=o.parent;out={}
    assert digest(b/'fit04_in/train.jsonl')==read(b/'fit04_in/manifest.json')['files']['train.jsonl']
    assert rows(b/'fit05_in/train.jsonl')[:2]==rows(b/'fit04_in/train.jsonl')
    assert read(b/'fit05_in/manifest.json')['code']==read(b/'fit04_in/manifest.json')['code']
    d=b/'fit05/result';old=b/'fit04/result'
    assert read(b/'audit_fit05/passed.json')['passed']
    for k in allowed(b):
        tr=[v for v in rows(d/'trace.jsonl') if v['tag']==k]
        short=[v for v in rows(old/'trace.jsonl') if v['tag']==k]
        opt=[v for v in rows(d/'steps.jsonl') if v['tag']==k]
        assert tr[:2]==short
        assert opt[0]==next(v for v in rows(old/'steps.jsonl') if v['tag']==k)
        assert all(v['entries']==v['tokens'] for v in tr)
        updates=read(b/'audit_fit05/updates.json')[k]
        assert updates['count']==len(opt)==12
        assert updates['sha']==digest(d/k/'adapter_model.safetensors')
        out[k]=dict(**updates,first_step_exact=True,grad_min=min(v['norm'] for v in opt),
            grad_max=max(v['norm'] for v in opt),loss=mean(v['loss'] for v in tr),match=sum(v['match'] for v in tr),
            limit=sum(v['tokens']==160 for v in tr),first_grad_min=min(v['first_grad'] for v in tr),
            last_grad_min=min(v['last_grad'] for v in tr))
        print(k,out[k])
    rates={}
    for f in ('advice02','train_advice01'):
        v=rows(b/f/'answers.jsonl');people={j['k']:j for j in rows(b/f/'jobs.jsonl')}
        rates[f]={}
        for k in out:
            js=[j for j,t in people.items() if t['arm']==k]
            logs=[t for t in rows(b/f/'log.jsonl') if t['k'] in js]
            rates[f][k]=dict(calls=len(logs),fallback=[people[t['k']]['i'] for t in v if t['k'] in js and not t['ok']],
                tokens=sum(t['usage']['total_tokens'] for t in logs))
    print(rates)
    o.mkdir()
    write(o/'checks.json',dict(results=out,usage=rates,base=digest(START),readout=read(b/'audit_fit05/passed.json')))
if __name__=='__main__':summarize(Path(sys.argv[1]))
