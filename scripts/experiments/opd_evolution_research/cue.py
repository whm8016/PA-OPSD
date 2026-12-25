"""Placement of the exact same tokens around an immutable on-policy draft, training side only."""
from .common import *
from .score import category,paired
from .conditions import GUARD
from .ship import package
from collections import Counter,defaultdict
import math
PLAN='备课位置约定.md'
ARMS=('NN','MN','NM','MM')

def tail(msg,plain):
    assert msg[0]==plain[0] and msg[1]['content'].startswith(plain[1]['content']+'\n'+GUARD+'\n')
    s=msg[1]['content'][len(plain[1]['content'])+1:]
    # Finish the unmodified generation. Do not tokenize the model's own words twice.
    return encode('<|im_end|>\n<|im_start|>user\n'+s+'<|im_end|>\n<|im_start|>assistant\n')
def variants(x):
    p=x['prompts']
    assert len(x['cuts'])==1
    k,draft=next(iter(x['cuts'].items()))
    assert k in ('p','e') and 151645 not in draft
    before={g:p[g] for g in 'NM'}
    for a in before.values():assert a['ids']==prompt(a['messages'])
    post={g:tail(t['messages'],p['P']['messages']) for g,t in before.items()}
    assert post['M']!=post['N'] and all(v[:5]==[151645,198,151644,872,198] and v[-5:]==[151645,198,151644,77091,198] for v in post.values())
    full={g:p[g[0]]['ids']+draft+post[g[1]] for g in ARMS}
    assert len({len(v) for v in full.values()})==1 and len({tuple(v) for v in full.values()})==4
    assert Counter(full['NM'])==Counter(full['MN'])
    assert len(full['NN'])+len(x['answers'][0])<4096
    return [dict(idx=x['idx']*2+j,q=x['q'],prompts=before,cuts={k:draft+post[g]},answers=x['answers'])
            for j,g in enumerate('NM')]

def prepare(out,origin,checked):
    z=read(use(checked,'verified.json'));src=use(origin,'tasks.jsonl')
    assert z['ok'] and z['teacher_mode']=='joint' and z['mode']=='full' and z['panel']==sha(src)
    assert z['worker']==sha(out/'code/probe_gpu.py')
    cases=rows(src); items=[v for t in cases for v in variants(t)]
    assert len(items)==112 and len(set(t['idx'] for t in items))==112
    lead=read(use(origin,'info.json'))['pilot'];n=2*len(lead)
    assert [x['idx']//2 for x in items[:n:2]]==lead
    lines(out/'samples.jsonl',rows(use(origin,'samples.jsonl')))
    lines(out/'tasks.jsonl',items)
    write(out/'sealed.json',dict(origin=origin,source=sha(src),proof=checked,worker=z['worker'],pilot=n,api=0,
       updates=0,plan=sha(ROOT/PLAN),positions=z['terms']))
    print('cases, pilot, arms',len(items),n,ARMS)
def send(out,stage,mode,cert=None):
    spec=read(use(stage,'sealed.json'));p=use(stage,'tasks.jsonl')
    assert spec['plan']==sha(ROOT/PLAN) and mode in ('pilot','full')
    assert spec['worker']==sha(out/'code/probe_gpu.py')
    if mode=='full':
        v=read(use(cert,'verified.json'))
        assert v['mode']=='pilot' and v['panel']==sha(p) and v['worker']==spec['worker']
    tasks=rows(p)
    if mode=='pilot':tasks=tasks[:spec['pilot']]
    flags=dict(mode=mode,scope='timing',teacher_mode='joint',panel=sha(p),stage0=stage,conditions=list('NM'),
               planned_updates=0,cert=cert)
    package(out,tasks,flags,['probe_gpu.py'],'probe_gpu.py',900)
def verify(out,stage):
    pin,r,cfg,z=audit_gpu(stage);seal=pin['stage0']
    info=read(use(seal,'sealed.json'));pilot=pin['mode']=='pilot'
    assert info['worker']==pin['files']['probe_gpu.py'] and pin['scope']=='timing' and info['plan']==sha(ROOT/PLAN)
    assert z['teacher']==pin['snapshot']==parent_check() and z['unchanged'] and not z['disabled']
    assert pin['conditions']==['N','M'] and cfg['trainable']==z['updates']==0 and not cfg['training']
    shift=read(r/'shift.json')
    assert len(shift)==1 and shift[0]['arm']=='M' and shift[0]['wrong_by_one']>1 and not shift[0]['shift_error']
    assert pin['panel']==sha(use(seal,'tasks.jsonl'))
    src=use(info['origin'],'tasks.jsonl')
    assert sha(src)==info['source']
    old={v['idx']:v for v in rows(src)}
    meta={v['idx']:v for v in rows(use(seal,'samples.jsonl'))}
    tasks=rows(ROOT/stage/'payload/tasks.jsonl')
    assert tasks==rows(use(seal,'tasks.jsonl'))[:len(tasks)] and len(tasks)==(info['pilot'] if pilot else 112)
    expected={(v['idx'],a):v for v in tasks for a in 'NM'}
    scores=[];pairs=defaultdict(dict);look={};terms=0
    for w in rows(r/'scores.jsonl'):
        j=w['idx'];i,h=divmod(j,2);u,b=divmod(i,2)
        a=w['arm'];arm=a+'NM'[h];x=expected.pop((j,a));s=old[i];m=meta[i]
        assert x==variants(s)[h] and m['idx']==i and m['real']==u and w['q']==m['q']==s['q'] and w['k']==m['k']
        assert w['offset']==len(x['prompts'][a]['ids'])+len(x['cuts'][w['k']])-1 and w['common']==0
        assert w['split']==next(h0 for h0,(p,q) in enumerate(zip(*s['answers'])) if p!=q)
        for seq,v in zip(x['answers'],w['obs'],strict=True):
            assert len(seq)==len(v['lp']) and all(math.isfinite(t) and t<=0 for t in v['lp'])
            assert math.isclose(math.fsum(v['lp']),v['total'],abs_tol=1.e-8)
            terms+=len(seq)
        t=s['positive'];yes,no=w['obs'][t],w['obs'][1-t];pos=w['split']
        assert yes['lp'][:pos]==no['lp'][:pos]
        gap=yes['total']-no['total']
        rec=dict(idx=u,q=w['q'],k=w['k'],cluster=m['cluster'],arm=arm,version=b,margin=gap,
             prob=1/(1+math.exp(-gap)),right_logp=yes['total'],wrong_logp=no['total'],first=yes['lp'][pos]-no['lp'][pos])
        scores.append(rec);pairs[u,arm][b]=rec;look[j,a]=w
    assert not expected and len(scores)==z['n']==2*len(tasks) and terms==z['terms']
    if not pilot:
        assert terms==info['positions']
        _,r0,_,_=audit_gpu(read(use(pin['cert'],'verified.json'))['stage'])
        for rec in rows(r0/'scores.jsonl'):assert rec==look[rec['idx'],rec['arm']]
    rows0=[]
    for (u,a),k in pairs.items():
        assert sorted(k)==[0,1]
        val={g:.5*(k[0][g]+k[1][g]) for g in ('margin','prob','right_logp','wrong_logp','first')}
        sign=category(k[0]['margin'],k[1]['margin'])
        rows0.append(dict(idx=u,arm=a,k=k[0]['k'],q=k[0]['q'],cluster=k[0]['cluster'],**val,
                   right=int(val['margin']>0),tie=int(val['margin']==0),both=int(sign=='rr'),order=sign))
    lines(out/'samples.jsonl',rows0);lines(out/'versions.jsonl',scores)
    write(out/'verified.json',dict(stage=stage,mode=pin['mode'],panel=pin['panel'],worker=info['worker'],
          n=len(scores),terms=terms,api=0,updates=0))
    print(pin['mode'],len(scores),terms)
def report(out,verified):
    v=read(use(verified,'verified.json'));assert v['mode']=='full' and v['n']==224
    arr=defaultdict(dict)
    for x in rows(use(verified,'samples.jsonl')):arr[x['idx']][x['arm']]=x
    facts=[];stat={}
    for layer,n in [('p',20),('e',8),('all',28)]:
        group=[t for t in arr.values() if layer=='all' or t['NN']['k']==layer]
        assert len(group)==n and all(set(t)==set(ARMS) for t in group)
        by={}
        for arm in ARMS:
            by[arm]=dict(n=n,prob=sum(t[arm]['prob'] for t in group)/n,order=dict(Counter(t[arm]['order'] for t in group)),
                **{k:sum(t[arm][k] for t in group) for k in ('both','right','tie')})
        for f,b in [('NM','MN'),('NM','NN'),('MN','NN'),('MM','MN'),('MM','NM')]:
            data=[];keys=['margin','prob','both','right','right_logp','wrong_logp','first']
            for t in group:
                l,r=t[f],t[b]
                data.append(dict(idx=l['idx'],q=l['q'],k=l['k'],cluster=l['cluster'],contrast=f+'-'+b,
                    flip=category(r['margin'],l['margin']),stable=category(r['both']-.5,l['both']-.5),
                    **{k:l[k]-r[k] for k in keys}))
            by[f+'-'+b]=paired(data,keys)|{k:dict(Counter(t[k] for t in data)) for k in ('flip','stable')}
            if layer=='all':facts.extend(data)
        stat[layer]=by
        print(layer,[(k,by[k]['right'],by[k]['both']) for k in ARMS],by['NM-MN']['flip'],by['NM-MN']['stable'])
    trigger=all(stat[l]['NM']['both']-stat[l][ref]['both']>=need for ref in ('MN','NN') for l,need in [('e',2),('p',0)])
    print('verify free edits:',trigger)
    lines(out/'samples.jsonl',facts);write(out/'report.json',stat)
    write(out/'info.json',dict(verified=verified,plan=sha(ROOT/PLAN),check_free=trigger,api=0,updates=0))
def run(out,op,*args):
    {'prepare':prepare,'ship':send,'verify':verify,'report':report}[op](out,*args)
