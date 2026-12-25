"""Rebuild test fixtures outside the delivery and verify the packaged, isolated entry."""
from .common import *
import subprocess
from .events import key,bank,fetch
from . import fresh
from .release_binding import Binder,LATEST
def run(out,package):
    pack=load(pin(package,root=NEW));base=NEW/package/'delivery'
    assert sha(base/'manifest.json')==pack['sha']
    assert all(sha(base/f)==h for f,h in pack['files'].items())
    assert {p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()}==set(pack['files'])|{'manifest.json'}
    stage=load(pin(pack['source'],root=NEW));_,store=fresh.package()
    candidates=Binder(store,version=LATEST)
    printed=rows(pin(stage['library'],'samples.jsonl',NEW))
    examples={(x['q'],x['plan']):x for x in printed}
    samples=[];cases=[]
    g=rows(pin(stage['source'],'samples.jsonl',NEW))
    for t in g:
        if t['split'] not in ('train','dev') or not t['covered']:continue
        k=key(t);q=t['q'];offer=candidates.offer(*k)
        eligible=(q,'HCXNF') in examples
        samples.append(dict(u=t['u'],q=q,split=t['split'],verified=eligible,n=len(offer.cards)))
        _,past=fetch(*k)
        history=[dict(sample_id=k[0],i=e['i'],pos=e['pos'],t=e['t'],q=e['q'],correct=e['y']) for e in past]
        a=dict(samples[-1],args=[*k,bank()[q]['body']],history=history)
        if eligible:
            a['w']={h:examples[q,h+'CXNF']['wording'] for h in 'AHU'}
            a['screen']={h:examples[q,h+'CXNF']['screen'] for h in 'AHU'}
            a['stats']={n:{i:z[i] for i in ['n_batches','batch_correct_rate','missing_reason']} for n,z in store.facts(*k).items()}
            a['offers']={}
            for arm in ['own','reverse','alias','none']:
                opt=candidates.offer(*k,arm);d=opt.visible()
                d['truth']={}
                for code,e in opt.cards:
                    step=next(y for y in past if y['i']==e.i)
                    assert step['q']==e.q and step['y']==e.correct
                    d['truth'][code]=step['t'].replace('T',' ')+'，你在题['+step['q']+']的这次作答中答'+('对' if step['y'] else '错')+'了。'
                a['offers'][arm]=d
        cases.append(a)
    dump(out/'samples.jsonl',samples)
    cmd=[sys.executable,'-I','-S','-B','-X','utf8',str(out/'code/standalone_check.py'),str(base),str(fresh.HOME)]
    age=[x for x in printed if x['screen']!='keep']
    result=subprocess.run(cmd,input=json.dumps(dict(cases=cases,age=age),ensure_ascii=False).encode('utf8'),capture_output=True,
        timeout=240,cwd=out,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise RuntimeError(result.stderr.decode('utf8')[-1050:])
    counts=json.loads(result.stdout)
    assert counts['verified']==52 and counts['unenrolled']==40 and counts['outputs']==52*4*36
    assert counts['positive_facts'] and counts['negative_facts']
    assert counts['verified_age']==96 and counts['age_allowed']==18 and counts['age_blocked']==72
    assert all(sha(base/f)==h for f,h in pack['files'].items())
    write(out/'verified.json',dict(stage=package,manifest=pack['sha'],n=len(samples),cases=counts,api=0,updates=0,flags=cmd[1:6]))
    print(counts)
