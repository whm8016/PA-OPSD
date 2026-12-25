"""Read-only integration check for lane 1. No answer keys, predictions or selection by feedback."""
from .common import *
from .events import sources,bank,key,fetch,received
from functools import lru_cache
import importlib.util
HOME=STATE/'handoff02/release'
DIGEST='f2de8aec779ea9f64565fa08ea05204ef0d8da505a92dc19f1afabfa3c8c669b'
@lru_cache(maxsize=1)
def package():
    assert sha(HOME/'manifest.json')==DIGEST
    manifest=load(HOME/'manifest.json')
    assert manifest['task']=='current_error' and manifest['version']=='lt-state-20261218.1'
    assert manifest['sha256']['lookup.py']=='8a52c01a8a0e8cd37b3f8cf22b1fdc54f55c2b0be226c4879281cb23dcf80a1c'
    for path,d in manifest['sha256'].items():assert sha(HOME/path)==d
    spec=importlib.util.spec_from_file_location('release_lookup',HOME/'lookup.py')
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib,lib.Store(HOME)
def run(out,old='cohort02'):
    lib,store=package()
    people,events=sources()
    prior={x['u']:x for x in rows(pin(old,'samples.jsonl',NEW))}
    samples=[];links=[];rejected=Counter()
    assert len(people)==len(store.index)==700 and len(store.items)==7652
    # Handoff02 expands the item catalogue. Re-evaluate cluster membership in each
    # version independently, never use a cluster digest as the cross-version join.
    clusters={q:store.get_item(q)['cluster'] for q in bank()}
    changed=[dict(q=q,before=bank()[q]['cluster'],after=v) for q,v in clusters.items() if bank()[q]['cluster']!=v]
    dump(out/'cluster_versions.jsonl',changed)
    delta=[]
    def reject(case,fn,*args):
        try:fn(*args)
        except lib.StateError:rejected[case]+=1
        else:raise AssertionError(case)
    for k,p in people.items():
        u=p['u'];q=p['q']
        state=store.get_state(*k)
        source,history=fetch(*k);assert source==p
        all_events=events[(u-1)*199:u*199]
        replay=[dict(sample_id=k[0],i=e['i'],pos=e['pos'],t=e['t'],q=e['q'],correct=e['y']) for e in all_events]
        assert store.replay(*k,replay)==state
        for x in replay:
            if lib.stamp(x['t'])>=lib.stamp(p['t']):x.update(q='unknown',correct=None)
        assert store.replay(*k,replay)==state
        assert state['prefix_size']==len(history)
        by={}
        for e,row in zip(history,state['evidence'],strict=True):
            assert e['u']==u and row['correct']==e['y'] and e['t']<p['t']
            assert row['t']==lib.stamp(e['t']) and all(e[kk]==row[kk] for kk in ('i','q','pos'))
            assert row['cluster']==clusters[e['q']] and e['cluster']==bank()[e['q']]['cluster']
            before=e['cluster']==bank()[q]['cluster']
            after=row['cluster']==clusters[q]
            if before!=after:delta.append(dict(u=u,q=q,old=e['q'],i=e['i'],before=before,after=after))
            by[row['i']]=row
        stats={}
        for name,c in state['channels'].items():
            sub=[t for t in by.values() if name in t['relations']]
            s=c['support_i'];w=c['counter_i']
            assert len(s)+len(w)==len(sub)==c['n_events']
            assert sorted(s)==sorted(t['i'] for t in sub if t['correct'])
            assert sorted(w)==sorted(t['i'] for t in sub if not t['correct'])
            assert c['n_batches']==len({t['t'] for t in sub})
            stats[name]=dict(n=len(sub),hits=len(s),misses=len(w),batches=c['n_batches'])
            if name in lib.LOCAL:
                assert all(t['first'] and t['cluster']!=store.get_item(q)['cluster'] for t in sub)
                for t in sub:assert store.resolve(*k,t['i'],name)==t
        reject('foreign_event',store.resolve,*k,u*199)
        reject('unknown_sample',store.get_state,k[0]+'_',q,p['t'])
        reject('wrong_channel',store.resolve,*k,(u-1)*199,'unseen')
        reject('wrong_task',store.get_state,*k,'error_prediction')
        reject('wrong_version',store.get_state,*k,lib.TASK,'lt-state-20261218.0')
        same=state['channels']['same_condition_role']
        picks=[]
        for field in ('support_i','counter_i'):
            if same[field]:
                i=max(same[field],key=lambda i:(by[i]['t'],-i))
                row=store.resolve(*k,i,'same_condition_role')
                assert row['correct']==int(field=='support_i')
                conflict=any(c['question_id']==row['q'] for c in state['opposing_retries'])
                picks.append(dict(i=i,q=row['q'],t=row['t'],y=row['correct'],conflicting_retry=conflict))
        for c in prior.get(u,{}).get('candidates',[]):
            x=c['event'];row=by[x['i']]
            assert x['q']==row['q'] and x['y']==row['correct']
            links.append(dict(split=p['split'],u=u,q=q,i=x['i'],source=x['q'],first=row['first'],
                 family=c['support'],relations=row['relations'],y=x['y']))
        it=store.get_item(q)
        samples.append(dict(**p,prefix=len(history),n_excluded=199-len(history),channels=stats,
             prior=u in prior,covered=bool(it['math']),image=it['has_image'],role_events=picks))
    dump(out/'samples.jsonl',samples);dump(out/'match.jsonl',links);dump(out/'deltas.jsonl',delta)
    def population(split):
        g=[x for x in samples if x['split']==split and x['covered']]
        return dict(n=len(g),qs=len(set(t['q'] for t in g)),image=sum(t['image'] for t in g),overlap=sum(t['prior'] for t in g),
            channels={c:dict(n=sum(t['channels'][c]['n']>0 for t in g),mixed=sum(t['channels'][c]['hits']>0 and
               t['channels'][c]['misses']>0 for t in g),events=sum(t['channels'][c]['n'] for t in g)) for c in lib.CHANNELS})
    dev=population('dev');train=population('train')
    counts=Counter(z for t in links if t['split']=='dev' for z in t['relations'])
    result=dict(release=DIGEST,old=old,prior=sha(pin(old,'samples.jsonl',NEW)),registry=sha(received('people.jsonl')),
        n=len(samples),prefix=sum(t['prefix'] for t in samples),excluded=sum(t['n_excluded'] for t in samples),rejected=rejected,
        train=train,dev=dev,dev_links=counts,cluster_label_changes=len(changed),same_cluster_changes=len(delta),
        program=sha(HERE/'state_release.py'),api=0,updates=0)
    assert len(links)==38 and result['prefix']+result['excluded']==139300
    write(out/'verified.json',result);print(dev,counts,result['prefix'],result['excluded'],rejected)
