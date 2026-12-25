"""Verified connection to lane 1 handoff03. Earlier runs retain their historical version."""
from .common import *
from .state_release import package as previous,DIGEST as V1
from .release_binding import LABEL,LATEST,STATIC,Binder,ticket
from .step_writer import Writer
from .events import sources,key
from functools import lru_cache
import importlib.util
import itertools
HOME=STATE/'handoff03/release'
DIGEST='ca60ec9519b6441bbb3e883d16cd654b120942e6273b744f94deaa7d7ab2e24b'
@lru_cache(maxsize=1)
def package():
    assert sha(HOME/'manifest.json')==DIGEST
    manifest=load(HOME/'manifest.json')
    assert manifest['task']=='current_error' and manifest['version']==LATEST and manifest['item_version']==STATIC
    assert manifest['sha256']['lookup.py']=='02ab0b2c5d7be232b940a658c06d38a59b30f1c3f922b6a9ff797242cc49fb6b'
    for path,d in manifest['sha256'].items():assert sha(HOME/path)==d
    spec=importlib.util.spec_from_file_location('handoff03_lookup',HOME/'lookup.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.VERSION==LATEST and module.ITEM_VERSION==STATIC
    return module,module.Store(HOME)
def run(out,base,prior,library):
    _,old=previous();lib,new=package()
    assert load(pin(base,root=NEW))['release']==V1
    assert load(pin(prior,root=NEW))['version']==base
    assert load(pin(library,root=NEW))['release']==V1
    approved={t['item'] for t in rows(pin(library,'reviewed.jsonl',NEW))}
    writer=Writer(new,approved,version=LATEST)
    checked={(v['q'],v['plan']):v['wording'] for v in rows(pin(library,'samples.jsonl',NEW))}
    older=Binder(old);current=Binder(new,version=LATEST)
    pop=rows(pin(base,'samples.jsonl',NEW));who,history=sources()
    auth={x['u']:x for x in rows(pin(prior,'samples.jsonl',NEW))}
    assert new.items==old.items and len(new.items)==7652 and len(pop)==len(new.index)==700
    counters=Counter()
    def reject(k,func,*x,**kw):
        try:func(*x,**kw)
        except (lib.StateError,ValueError):counters[k]+=1
        else:raise AssertionError(k)
    result=[];count=Counter()
    for t in pop:
        u=t['u'];k=key(t)
        assert who[k]['u']==u
        a=old.get_state(*k);b=new.get_state(*k)
        assert a['version']==LABEL and b['version']==LATEST
        assert all(x['version']==LABEL for x in a['channels'].values())
        # State and channel versions are the only expected data changes.
        a['version']=LATEST
        for z in a['channels'].values():z['version']=LATEST
        assert a==b
        seq=[dict(sample_id=k[0],i=e['i'],pos=e['pos'],t=e['t'],q=e['q'],correct=e['y'])
             for e in history[(u-1)*199:u*199]]
        assert new.replay(*k,seq)==b
        i=b['prefix_size'];assert i==t['prefix']
        if i:
            reject('missing_last',new.replay,*k,seq[:i-1]+seq[i:])
            reject('changed_answer',new.replay,*k,[dict(seq[0],correct=1-seq[0]['correct'])]+seq[1:])
            reject('different_sample',new.replay,*k,[dict(seq[0],sample_id='not_the_same')]+seq[1:])
        assert new.replay(*k,[v if j<i else dict(v,q='unknown',correct=None) for j,v in enumerate(seq)])==b
        reject('wrong_version',new.get_state,*k,version=LABEL)
        reject('wrong_cutoff',new.get_state,k[0],k[1],'2000-01-01T00:00:00')
        fact=new.facts(*k)
        assert set(fact)=={'overall','recent3'}
        for what,z in fact.items():
            assert all(b['channels'][what][f]==v for f,v in z.items())
            assert not set(z).intersection(['support_i','counter_i','first_time','last_time','events','sample_id'])
        record=dict(u=u,q=t['q'],split=t['split'],n=i,excluded=199-i,matched=True,bindings=0,steps=0)
        if u in auth:
            notes=auth[u];assert t['split'] in ('dev','train') and t['covered']
            expected={(x['code'],x['i'],x['correct'],x['q']) for x in notes['events']}
            assert current.offer(*k).visible()==notes['prompt']
            trial=Counter()
            for arm in ('own','alias','reverse','none'):
                o=current.offer(*k,arm);before=older.offer(*k,arm)
                assert o.visible()==before.visible() and o.tag!=before.tag
                reject('earlier_receipt',current.bind,*k,arm,before.tag,'ACXNF')
                if arm=='own':assert {(j,e.i,e.correct,e.q) for j,e in o.cards}==expected
                if arm=='none':assert not o.cards
                for opt in itertools.product(*o.visible()['choices']):
                    p=''.join(opt);reply=current.bind(*k,arm,o.tag,p)
                    item=dict(o.cards).get(p[2])
                    valid=item is not None and p[3] in ('B','P' if item.correct else 'R')
                    if valid:
                        v=new.resolve(*k,reply['i'],'same_condition_role')
                        assert v['q']==item.q and v['correct']==item.correct and v['t']==item.time and v['t']<b['cutoff']
                        fact0=v['t'].replace('T',' ')+'，你在题['+v['q']+']的这次作答中答'+('对' if v['correct'] else '错')+'了。'
                        assert reply==dict(status='accepted',fact=fact0,bridge=item.bridge,i=item.i)
                    else:assert not reply['fact'] and not reply['bridge'] and reply['i'] is None
                    assert (reply['status']=='accepted')==valid
                    trial[reply['status']]+=1
            assert dict(trial)==notes['counts']
            record['bindings']=sum(trial.values());count.update(trial)
            it=new.get_item(t['q'])
            for h,s,f in itertools.product('AHU','OCL','SFW'):
                plan=h+s+'XN'+f;w=writer.write(*k,plan)
                if ticket(it) in approved:
                    assert w['text']==checked[t['q'],plan]
                    record['steps']+=1
                else:
                    assert w['reason']=='not_reviewed'
                    counters['unreviewed_step']+=1
        result.append(record)
    dump(out/'samples.jsonl',result)
    v=dict(source=base,release=DIGEST,previous=V1,prior=prior,library=library,states=len(result),
        events=sum(x['n'] for x in result),excluded=sum(x['excluded'] for x in result),invalid=counters,
        trials=sum(count.values()),verified_steps=sum(x['steps'] for x in result),counts=count,
        code={x:sha(HERE/(x+'.py')) for x in ('fresh','release_binding','step_writer','step_arithmetic')},api=0,updates=0)
    assert v['trials']==119232 and v['events']==138484 and counters['earlier_receipt']==368
    write(out/'verified.json',v)
    print(counters,v['states'],v['trials'],v['verified_steps'])
