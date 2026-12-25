"""Within one current problem, check the only changing token at a real old outcome."""
from .common import *
from .panels import encoder
from .binding import message_hash
from .phrases import VIEWS
from statistics import fmean
from itertools import combinations
def run(out,readout):
    a=load(pin(readout,root=NEW))
    assert a['split']=='dev'
    w=load(pin(a['phase'],root=NEW))
    stage=load(pin(w['source'],root=NEW))['phase']
    phase=load(pin(stage,root=NEW))
    r=rows(pin(stage,'samples.jsonl',NEW))
    supplied=rows(pin(readout,'examples.jsonl',NEW));records={x['u']:x for x in supplied}
    assert len(r)==684 and len(records)==19
    submitted=load(pin(phase['gpu'],root=NEW))['panel']
    raw={x['key']:x for x in rows(pin(submitted,'tasks.jsonl',NEW))}
    def inputs(x):
        t=[raw[k] for pairs in x['jobs'].values() for _,k in pairs]
        assert len(t)==4 and all(row['ids']==t[0]['ids'] for row in t)
        assert x['ids']==message_hash(t[0]['ids'])
        return t[0]['ids']
    def gap(x,style):return x[style]['all']['P']-x[style]['all']['R']
    same=defaultdict(list)
    endings=Counter()
    for x in r:
        for form in ('short','long'):endings[form+'_raw']+=x[form]['winner']!=x[form]['no_eos']['winner']
        same[x['ids']].append(x)
    assert len(same)==520
    for k,group in same.items():
        for form in ('short','long'):
            assert all(x[form]==group[0][form] for x in group)
            x=group[0][form]
            endings[form+'_unique']+=x['winner']!=x['no_eos']['winner']
    uses={(x['u'],x['view'],x['condition']):x for x in r if x['which']=='use'}
    responses=[];duals=[];stats={}
    person=[t['u'] for t in supplied if t['record']]
    for v in VIEWS:
        ids=defaultdict(list);view=[]
        for u in person:
            e=records[u]['record'];t=uses[u,v,'own'];b=uses[u,v,'hidden']
            old=inputs(t);hid=inputs(b)
            mismatch=[i for i,(a,c) in enumerate(zip(old,hid,strict=True)) if a!=c]
            assert len(mismatch)==1
            j=mismatch[0];y=e['correct']
            assert encoder().decode([old[j]])==('对' if y else '错')
            assert encoder().decode([hid[j]])=='？'
            ids[(t['q'],e['q'],b['ids'])].append(u)
            info=dict(u=u,q=t['q'],old=e['q'],y=y,view=v,at=j,visible=t['ids'],masked=b['ids'])
            for form in ('short','long'):
                shown=gap(t,form);hidden=gap(b,form)
                info[form]=dict(real=t[form]['winner'],hidden=b[form]['winner'],correct=t[form]['winner']==('P' if y else 'R'),
                     unmasked=shown,masked=hidden,delta=(shown-hidden)*(1 if y else -1))
            responses.append(info);view.append(info)
        for (q,q2,k),people in ids.items():
            for i,l in combinations(people,2):
                x=uses[i,v,'own'];y=uses[l,v,'own']
                if x['outcome']==y['outcome']:
                    assert x['ids']==y['ids'];continue
                a,b=(x,y) if x['outcome'] else (y,x)
                p=inputs(a);r2=inputs(b)
                diff=[j for j,(s,t) in enumerate(zip(p,r2,strict=True)) if s!=t]
                assert len(diff)==1
                j=diff[0];assert encoder().decode([p[j]])=='对' and encoder().decode([r2[j]])=='错'
                duals.append(dict(q=q,old=q2,view=v,right=a['u'],wrong=b['u'],right_hash=a['ids'],wrong_hash=b['ids'],
                   changed=j,before=p[j],after=r2[j],shared_mask=k,
                   short=[gap(a,'short'),gap(b,'short')],long=[gap(a,'long'),gap(b,'long')]))
        def status(style):
            x=[t[style] for t in view]
            return dict(correct=sum(t['correct'] for t in x),relative_improvement=sum(t['delta']>0 for t in x),
                        changed=sum(t['real']!=t['hidden'] for t in x),delta_mean=fmean(t['delta'] for t in x),
                        unseen=Counter(t['hidden'] for t in x),
                        no_evidence=Counter(uses[u,v,'none'][style]['winner'] for u in records))
        stats[v]={k:status(k) for k in ['short','long']}
    assert len(responses)==24
    repeats={v:{(x['right_hash'],x['wrong_hash']) for x in duals if x['view']==v} for v in VIEWS}
    # These counts are not independent. Two pupils sharing a prompt contribute one model evaluation.
    z=dict(source=readout,people=len(person),questions=len({t['q'] for t in responses}),
         distinct_real=len({t['visible'] for t in responses if t['view']=='base'}),
         masked=len({t['masked'] for t in responses if t['view']=='base'}),distinct_pairs={k:len(y) for k,y in repeats.items()},
         contrasts=len(duals),endings=endings,api=0,updates=0)
    assert z['distinct_real']==5 and z['masked']==4 and set(z['distinct_pairs'].values())=={1}
    dump(out/'samples.jsonl',responses);dump(out/'twins.jsonl',duals)
    write(out/'groups.json',stats);write(out/'verified.json',z)
    print(z);print(stats['base'])
