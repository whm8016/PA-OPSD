"""Reconcile the real pupil choices with a portable proposal validator and compact viewer data."""
from .common import *
from .phrases import group,VIEWS,SLOTS,variants
from .fresh import HOME
from .events import key
import importlib
def run(out,phase,checked):
    install=load(pin(checked,root=NEW))
    package=install['stage'];base=NEW/package/'delivery'
    assert sha(base/'manifest.json')==install['manifest']
    assert all(sha(base/f)==h for f,h in load(base/'manifest.json')['files'].items())
    sys.path.insert(0,str(base))
    mod=importlib.import_module('longtutor_planning')
    assert Path(mod.__file__).resolve()==(base/'longtutor_planning/__init__.py').resolve()
    engine=mod.Harness(HOME)
    cfg=load(pin(phase,root=NEW));split=cfg['split']
    report=load(pin(cfg['source'],root=NEW))
    audit=load(pin(report['phase'],root=NEW))
    people={t['u']:t for t in group(split,audit['gate'])}
    examples=rows(pin(phase,'examples.jsonl',NEW))
    complete=rows(pin(phase,'samples.jsonl',NEW))
    assert cfg['n']==len(people)==len(examples)
    data=[];totals=Counter();per=[]
    for t in examples:
        u=t['u'];p=people[u];args=(*key(p),t['question'])
        rq=engine.prepare(*args)
        assert rq.reason=='verified'
        v=rq.public();assert v['available']==(t['record'] is not None)
        if v['cards']:
            assert len(v['cards'])==1 and v['cards'][0]['outcome']==('对' if t['outcome'] else '错')
        def test(y):
            z=engine.respond(*args,rq.receipt,y['plan'])
            assert z['body']==y['text'] and z['gate']==y['gate']
            if z['verified_age']:
                assert y['conservative'] is None and t['q']==('2999' if split=='dev' else '2822') and z['body'] in z['shown']
            else:assert z['shown']==y['conservative']
            assert (z['reference']==(bool(y['fact']) and y['plan'][0]!='U'))
            assert (z['relation']==(bool(y['bridge']) and y['plan'][0]=='H'))
            if z['reference']:
                assert y['event']==t['record']['i']
                assert '['+t['record']['q']+']' in z['shown']
            if z['relation']:assert t['record']['bridge'] in z['shown']
            totals['replayed']+=1;totals['age_counts']+=z['verified_age']
            return z
        writeups={}
        for y in complete:
            if y['u']!=u:continue
            z=test(y)
            writeups.setdefault(y['arm'],{})[y['style']]=z['shown']
            per.append(dict(u=u,q=t['q'],arm=y['arm'],style=y['style'],given=y['detail'],event=y['event'],out=z))
        chosen={a:test(y) for a,y in t['setups'].items()}
        for label,y in chosen.items():
            for field in ('reference','relation','verified_age'):
                totals[label+'_'+field]+=y[field]
        data.append(dict(**t,portable=chosen,public=v,conditional=writeups))
    assert len(per)==len(complete)
    dump(out/'samples.jsonl',per);dump(out/'examples.jsonl',data)
    write(out/'choices.json',{k:{v:variants(k,v)[0] for v in VIEWS} for k in SLOTS})
    write(out/'verified.json',dict(phase=phase,manifest=install['manifest'],split=split,n=len(people),
         rows=len(per),checks=totals,api=0,updates=0))
    print(totals)
