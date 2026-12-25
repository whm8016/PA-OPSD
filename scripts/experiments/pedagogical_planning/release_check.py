"""Exhaustive program checks on authenticated events. Never a score for a policy."""
from .common import *
from .state_release import package,DIGEST
from .release_binding import Binder,CHANNEL,PAIR
from .events import key,bank
import itertools
def run(out,version):
    lib,store=package()
    z=load(pin(version,root=NEW));assert z['release']==DIGEST
    allrows=[x for x in rows(pin(version,'samples.jsonl',NEW)) if x['split'] in ('train','dev') and x['covered']]
    service=Binder(store);verified=[];hearts=[];observed=set();train=[];dev=[]
    groups={s:Counter() for s in ['train','dev']}
    for j,t in enumerate(allrows):
        args=key(t);side=t['split'];stats=groups[side]
        stats['people']+=1
        offer=service.offer(*args)
        target={e['i']:e for e in t['role_events'] if not e['conflicting_retry']}
        assert {v.i for _,v in offer.cards}==set(target)
        stats['offered']+=len(target);stats['with_card']+=int(bool(target))
        record=dict(u=t['u'],q=t['q'],split=side,prompt=offer.visible(),events=[])
        for code,entry in offer.cards:
            old=target[entry.i];r=store.resolve(*args,entry.i,CHANNEL)
            assert old['q']==entry.q==r['q'] and old['y']==entry.correct and old['t']==entry.time==r['t']
            rec=dict(code=code,**vars(entry),body=bank()[entry.q]['body'])
            record['events'].append(rec);observed.add((t['q'],entry.q));stats['prior_correct']+=entry.correct
            assert str(entry.q) not in str(offer.visible()) and entry.time not in str(offer.visible())
            assert entry.correct in (0,1) and type(entry.correct)==int
        count=Counter()
        for arm in ['own','reverse','alias','none']:
            o=service.offer(*args,arm)
            if arm=='none':assert not o.cards and not o.visible()['available'] and o.visible()['support_batches']==None
            else:assert {e.i for _,e in o.cards}==set(target)
            for chars in itertools.product(*o.visible()['choices']):
                choice=''.join(chars);reply=service.bind(*args,arm,o.tag,choice)
                e=dict(o.cards).get(choice[2]);use=choice[3]
                expected=e is not None and (use=='B' or use==('P' if e.correct else 'R'))
                assert expected==(reply['status']=='accepted')
                if expected:
                    assert reply['i']==e.i and reply['bridge']==PAIR[t['q'],e.q]
                    assert ('答对了' in reply['fact'])==bool(e.correct) and ('答错了' in reply['fact'])!=bool(e.correct)
                    assert e.time.replace('T',' ') in reply['fact'] and '['+e.q+']' in reply['fact']
                else:assert reply['fact']==reply['bridge']=='' and reply['i'] is None
                count[reply['status']]+=1
            assert service.bind(*args,arm,o.tag,'ACKPN')['status']=='invalid'
            # Check a receipt from a different request (even if the same text can be generated).
            other=service.offer(*key(allrows[j-1]),arm)
            for tag in (other.tag,o.tag+'1',service.offer(*args,'alias' if arm!='alias' else 'own').tag):
                try:service.bind(*args,arm,tag,'ACXNF')
                except ValueError:stats['rejected_receipts']+=1
                else:raise AssertionError('accepted another request')
        assert sum(count.values())==4*324
        stats.update(count);verified.append(dict(**record,counts=count))
        if side=='train':train.append(record)
        else:dev.append(record)
    assert observed==set(PAIR) and len(train)==73 and len(dev)==19
    dump(out/'samples.jsonl',verified)
    dump(out/'train_offers.jsonl',train)
    write(out/'verified.json',dict(release=DIGEST,version=version,n=len(allrows),trials=len(verified)*4*324,groups=groups,
        pairs=len(observed),code=sha(HERE/'release_binding.py'),api=0,updates=0))
    print(groups)
