"""How and where does the verified training-only reminder change a fixed teacher?"""
from collections import defaultdict
import random,math
from .common import *
from .admit import norm,parse_claims
from .score import paired
PLAN='经验传递核验约定.md'
KEYS=('visible','continue','neutral','lesson')

def span(ids,text,quote):
    """Cover every character with original tokens. Keep split UTF-8 codepoints together."""
    assert quote and norm(quote)==quote and decode(ids)==text
    pos=norm(text).index(quote)
    intervals=[]
    for i in range(len(ids)+1):
        pre=decode(ids[:i])
        if text.startswith(pre):
            intervals.append((i,len(norm(pre))))
    a=max(i for i,k in intervals if k<=pos)
    b=min(i for i,k in intervals if k>=pos+len(quote))
    part=decode(ids[a:b])
    assert quote in norm(part) and decode(ids[:a])+part+decode(ids[b:])==text
    return [a,b,part]

def prepare(out,clusters,*proofs):
    assert proofs and len(set(proofs))==len(proofs)
    byid={z['idx']:z for z in rows(use(clusters,'samples.jsonl'))}
    unique={};links=[];seeds=[];visible={};anchor={}
    assert len(byid)==32
    def grab(t,y,ended,kind):
        k=(t['idx'],tuple(y),kind)
        if k not in unique:
            i=t['idx'];v=byid[i]
            assert v['q']==t['q'] and v['u']==t['u']
            assert anchor.setdefault(i,t)==t
            c=dict(visible=t['public'],**t['teachers'])
            assert tuple(c)==KEYS
            for a in c.values():assert a['ids']==prompt(a['messages']) and len(a['ids'])+len(y)<=4096
            assert len(c['lesson']['ids'])==len(c['neutral']['ids'])==len(c['continue']['ids'])+44
            unique[k]=dict(idx=len(unique),source=i,q=t['q'],cluster=v['cluster'],contexts=c,ids=y,
                    ended=ended,kind=kind,cut=t['cut'] if kind=='demo' else None)
        return unique[k]['idx']
    for proof in proofs:
        trace=read(use(proof,'report.json'))
        ver=read(use(trace['source'],'verified.json'))
        assert ver['phase']=='second' and ver['mode']=='formal' and ver['ok'] and ver['teacher_mode']=='joint'
        seed=ver['seed'];assert seed not in seeds and trace['seed']==seed
        seeds.append(seed);stage=ver['stage']
        pin,r,cfg,done=audit_gpu(stage)
        assert pin['snapshot']==done['teacher']==ver['teacher'] and pin['batch']==4
        assert pin['files']['tutor_steps.py']==sha(out/'code/tutor_steps.py')
        train={z['idx']:z for z in rows(ROOT/stage/'payload/tasks.jsonl')}
        rec=rows(r/'rollouts.jsonl')
        assert set(train)==set(byid) and len(rec)==len({(v['arm'],v['idx']) for v in rec})==96
        for z in rec:
            i=z['idx'];t=train[i];arm=z['arm']
            assert z['frozen']==pin['snapshot'] and z['student']==z['generator'] and z['a']==.5
            assert z['teacher']==t['teachers'][arm]['ids'] and z['prompt']==t['public']['ids']
            assert z['target']==t['target']==encode(t['example'])+[151645]
            assert z['content']==decode(z['tokens'][:len(z['tokens'])-int(z['ended'])])
            assert z['ended']==(z['tokens'][-1] in cfg['stops'])
            j=grab(t,z['tokens'],z['ended'],'draft')
            visible[j]=z['content']
            links.append(dict(idx=j,source=i,q=z['q'],seed=seed,arm=arm,step=z['step'],lp=z['teacher_logp'],
                              student=z['student_logp'],length=len(z['tokens']),ended=z['ended']))
            grab(t,t['target'],True,'demo')
    panel=list(unique.values())
    assert len(links)==96*len(seeds) and len(panel)==len(visible)+32
    keys={t:k for k,t in enumerate(random.Random(36083).sample(sorted(set(visible.values())),len(set(visible.values()))))}
    blinded=[dict(no=k,answers={str(k):txt}) for txt,k in keys.items()]
    for z in links:z['code']=keys[visible[z['idx']]]
    lines(out/'samples.jsonl',blinded);lines(out/'unread.jsonl',blinded)
    lines(out/'links.jsonl',links);lines(out/'panel.jsonl',panel)
    cfg=dict(proofs=proofs,seeds=seeds,plan=sha(ROOT/PLAN),sha=sha(out/'samples.jsonl'),unread=len(keys),
             tasks=len(panel),links=len(links),api=0,steps=0,claims=sha(use('screen01','plan.json')))
    write(out/'info.json',cfg)
    print(cfg)

def seal_codes(out,panel,labels):
    h=read(use(panel,'info.json'))
    assert h['plan']==sha(ROOT/PLAN) and h['claims']==sha(use('screen01','plan.json'))
    assert set(h['seeds'])=={'42','314'} and len(h['proofs'])==2
    path=DATA/(labels+'.txt')
    codes=parse_claims(path,h,rows(use(panel,'samples.jsonl')))
    tasks=rows(use(panel,'panel.jsonl'));links=rows(use(panel,'links.jsonl'))
    count=0
    for z in links:
        t=tasks[z['idx']];assert z['idx']==t['idx'] and z['source']==t['source'] and t['kind']=='draft'
        piece=codes[z['code']]
        z['quote']=piece;z['excerpt']=None
        if piece:
            seq=t['ids'][:len(t['ids'])-int(t['ended'])]
            z['excerpt']=span(seq,decode(seq),piece);count+=1
    assert len(links)==192 and count>0
    taken=[]
    for typ in [True,False]:
        for seed in h['seeds']:
            for arm in KEYS[1:]:
                arr=[z for z in links if z['seed']==seed and z['arm']==arm and bool(z['quote'])==typ and z['idx'] not in taken]
                if arr:taken.append(max(arr,key=lambda z:z['length'])['idx'])
    for t in tasks:
        if t['kind']=='demo' and t['source'] in {tasks[z]['source'] for z in taken}:taken.append(t['idx'])
    order=taken+[z for z in range(len(tasks)) if z not in taken]
    assert sorted(order)==list(range(len(tasks))) and len(taken)>4
    lines(out/'tasks.jsonl',[tasks[z] for z in order])
    lines(out/'samples.jsonl',links)
    cfg=dict(panel=panel,plan=h['plan'],n=len(tasks),pilot=len(taken),tagfile=sha(path),F=count,api=0,updates=0)
    write(out/'info.json',cfg);print(cfg)

def ship(out,panel,mode,gate='none'):
    from .ship import package
    h=read(use(panel,'info.json'));assert h['plan']==sha(ROOT/PLAN)
    tasks=rows(use(panel,'tasks.jsonl'));assert len(tasks)==h['n']
    assert mode in ('pilot','full')
    if mode=='pilot':tasks=tasks[:h['pilot']]
    else:
        pre=read(use(gate,'verified.json'))
        assert pre['mode']=='pilot' and pre['panel']==panel and pre['ok']
        for k,v in pre['workers'].items():assert sha(out/'code'/k)==v
    spec=dict(planned_updates=0,mode=mode,scope='same_prefix_experience',panel=panel,gate=gate,
              proof=sha(use(panel,'tasks.jsonl')),teacher_mode='joint')
    package(out,tasks,spec,['xp_gpu.py','tutor_steps.py'],'xp_gpu.py',1800)

def verify(out,stage):
    pin,r,cfg,end=audit_gpu(stage)
    assert pin['scope']=='same_prefix_experience' and pin['snapshot']==parent_check()==end['teacher']
    assert end['unchanged'] and end['updates']==pin['planned_updates']==cfg['trainable']==0 and not cfg['training']
    panel=pin['panel'];h=read(use(panel,'info.json'));assert h['plan']==sha(ROOT/PLAN)
    assert sha(use(panel,'tasks.jsonl'))==pin['proof']
    mode=pin['mode']
    tasks=rows(ROOT/stage/'payload/tasks.jsonl')
    assert tasks==rows(use(panel,'tasks.jsonl'))[:len(tasks)] and len(tasks)==(h['n'] if mode=='full' else h['pilot'])
    data=rows(r/'lp.jsonl')
    if mode=='full':
        c=read(use(pin['gate'],'verified.json'))
        _,old,_,_=audit_gpu(c['stage'])
        assert c['mode']=='pilot' and c['panel']==panel and rows(old/'lp.jsonl')==data[:c['n']]
    items={(t['idx'],a):t for t in tasks for a in KEYS}
    logs=defaultdict(dict)
    for z in data:
        i=z['idx'];a=z['arm'];t=items.pop((i,a));x=t['contexts'][a]
        assert z['q']==t['q'] and z['offset']==len(x['ids'])-1 and x['ids']==prompt(x['messages'])
        assert z['n']==len(t['ids'])==len(z['lp']) and all(math.isfinite(d) and d<=0 for d in z['lp'])
        if i==tasks[0]['idx']:
            s=z['shift'];assert s['shift_error']==0 and s['negative']>1 and s['start']==z['offset'] and s['n']==z['n']
        logs[i][a]=z['lp']
    assert not items and len(data)==end['n'] and sum(x['n'] for x in data)==end['terms']
    checked=[]
    for x in rows(use(panel,'samples.jsonl')):
        i=x['idx']
        if i not in logs:continue
        a=x['arm'];d=[abs(b-c) for b,c in zip(logs[i][a],x['lp'],strict=True)]
        assert max(d)==0,(i,a,max(d))
        checked.append(dict(idx=i,q=x['q'],seed=x['seed'],arm=a,n=len(d),absmax=max(d)))
    assert checked and (mode=='pilot' or len(checked)==192)
    lines(out/'samples.jsonl',checked)
    receipt=dict(mode=mode,panel=panel,stage=stage,n=len(data),terms=end['terms'],rollouts=len(checked),
               original_tokens=sum(x['n'] for x in checked),max_error=0,api=0,steps=0,ok=True,
               workers={k:pin['files'][k] for k in ('xp_gpu.py','tutor_steps.py')})
    write(out/'verified.json',receipt);print(receipt)

def difference(logs,a,b,left,right,student=None):
    deltas=[u-v for u,v in zip(logs[left][a:b],logs[right][a:b],strict=True)]
    probs=lambda key:[math.exp(v) for v in logs[key][a:b]]
    n=b-a;assert n==len(deltas)>0
    diff=math.fsum(deltas)
    out=dict(tokens=n,mean_lp=diff/n,total_lp=diff,first=deltas[0],less=int(diff<0),equal=int(diff==0),
             change=(math.fsum(probs(left))-math.fsum(probs(right)))/n,
             down=sum(v<0 for v in deltas),up=sum(v>0 for v in deltas))
    if student is not None:
        assert len(student)==len(logs[left])
        p=[math.exp(v) for v in student[a:b]]
        for mode in (left,right):
            # Projection of negative gradient onto just one observed coordinate per row.
            g=[t-u for t,u in zip(probs(mode),p,strict=True)]
            out.update({mode+'_pressure':math.fsum(g)/n,mode+'_up':sum(v>0 for v in g),
                        mode+'_push':int(math.fsum(g)>0),mode+'_scaled':math.fsum(g)*.5/(4*len(student))})
    return out

def report(out,verified):
    h=read(use(verified,'verified.json'));assert h['ok'] and h['mode']=='full'
    pin,r,cfg,end=audit_gpu(h['stage'])
    panel=h['panel'];assert read(use(panel,'info.json'))['plan']==sha(ROOT/PLAN)
    tasks={r['idx']:r for r in rows(use(panel,'tasks.jsonl'))}
    logs=defaultdict(dict)
    for z in rows(r/'lp.jsonl'):logs[z['idx']][z['arm']]=z['lp']
    samples=[];ledger=defaultdict(list)
    def save(t,kind,start,stop,person=None):
        i=t['idx'];l=logs[i]
        assert set(l)==set(KEYS)
        for x,y in [('lesson','neutral'),('lesson','continue'),('neutral','continue'),('continue','visible')]:
            mode=x+'-'+y;student=person['student'] if person else None
            obs=difference(l,start,stop,x,y,student)
            who={k:person[k] for k in ('seed','arm','step','code','quote')} if person else {}
            row=dict(idx=i,source=t['source'],q=t['q'],cluster=t['cluster'],kind=kind,mode=mode,start=start,stop=stop,
                     text=decode(t['ids'][start:stop]),**who,**obs)
            samples.append(row);ledger[mode,kind,'all'].append(row)
            if person:
                for group in [person['seed'],person['arm'],person['seed']+'_'+person['arm']]:
                    ledger[mode,kind,group].append(row)
    for t in tasks.values():
        if t['kind']=='demo':
            n=len(t['ids']);cut=t['cut']
            assert t['ids'][-1]==151645 and 0<cut<n-1
            save(t,'math',0,cut);save(t,'ask',cut,n-1);save(t,'eos',n-1,n)
    cohort=defaultdict(list)
    for z in rows(use(panel,'samples.jsonl')):
        t=tasks[z['idx']];assert t['ids'] and t['kind']=='draft' and logs[t['idx']][z['arm']]==z['lp']
        cohort[z['seed']+'_'+z['arm']].append(z)
        save(t,'rollout',0,len(t['ids']),z)
        if z['excerpt']:
            a,b,p=z['excerpt'];assert z['quote'] in norm(p) and p==decode(t['ids'][a:b])
            save(t,'assertion',a,b,z)
    assert len(cohort)==6 and all(len(v)==32 for v in cohort.values())
    summary={}
    for (mode,k,g),v in ledger.items():
        names=['mean_lp','total_lp','first','less','change']
        if k in ('assertion','rollout'):names+=[a+'_'+b for a in mode.split('-') for b in ('pressure','push','scaled')]
        metric=paired(v,names)
        summary.setdefault(mode,{}).setdefault(k,{})[g]=dict(**metric,unique=len({z['idx'] for z in v}),
                totals={f:sum(r[f] for r in v) for f in ('tokens','less','equal','down','up')+tuple(a for a in names if a.endswith('_push'))})
        if mode=='lesson-neutral' and g=='all':print(k,len(v),metric['questions'],metric['mean']['mean_lp'],metric['ci95']['mean_lp'])
    lines(out/'samples.jsonl',samples)
    write(out/'summary.json',summary)
    write(out/'info.json',dict(verified=verified,plan=sha(ROOT/PLAN),api=0,steps=0,exposure={
          k:sum(bool(z['excerpt']) for z in v) for k,v in cohort.items()}))

def run(out,mode,*args):
    return dict(prepare=prepare,seal=seal_codes,ship=ship,verify=verify,report=report)[mode](out,*args)
