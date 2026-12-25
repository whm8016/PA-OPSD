"""Link archived conditional math pairs to the exact training and teacher versions."""
from .common import *
from collections import Counter,defaultdict
from .score import paired,category
import math
PLAN='学生完整步骤复核约定.md'
WORKERS=['step_read_gpu.py','probe_gpu.py','free_gpu.py']
def prepare(out,old,current,seen,screen,train):
    train32=rows(use(train,'tasks.jsonl'));check22=rows(use(screen,'tasks.jsonl'))
    group={r['idx']:s for s,arr in [('update',train32),('screen',check22)] for r in arr}
    assert len(group)==54 and len(train32)==32 and len(check22)==22
    reached={v['idx']:v for v in rows(use(seen,'samples.jsonl'))}
    by_idx={};refs={};items=[];tasks=[]
    for wave,ref in [('prior',current),('old',old)]:
        check=read(use(ref,'verified.json'));a,r,c,h=audit_gpu(check['source'])
        assert h['unchanged'] and check['ok'] and check['mode']=='full' and not h['updates']
        if 'teacher_mode' in a:
            assert h['teacher_mode']==a['teacher_mode']=='joint' and h['disabled']==0
        else:
            # First teacher run predates the base-only switch. Only admit its exact unmodified worker.
            assert wave=='old' and a['files']['probe_gpu.py']==check['worker']=='c43e69d70691d8d01ccb2fea5d39f2f0fec827310814824bddc0d16114810263'
            assert 'disable_adapter' not in (r.parent/'payload/probe_gpu.py').read_text('utf8')
        assert h['teacher']==a['snapshot']==parent_check()
        assert a['panel']==sha(use(a['origin'],'tasks.jsonl'))==check['panel']
        bank=rows(use(a['origin'],'tasks.jsonl'))
        gold={(t['idx'],t['k'],t['arm']):t for t in rows(use(ref,'samples.jsonl'))}
        raw={(t['idx'],t['k']):t for t in rows(r/'scores.jsonl') if t['arm']=='P'}
        for t in bank:
            i=t['idx'];p=t['prompts']['P'];y=t['positive']
            assert set(p)=={'messages','ids'} and p['ids']==prompt(p['messages']) and y in (0,1)
            if wave=='prior':
                assert i in reached and group[i]=='update'
                assert len(t['answers'][0])==len(t['answers'][1])
            else:by_idx[i]=t
            for cut,prefix in t['cuts'].items():
                if cut=='empty':continue
                k=(i,cut)
                label=gold[i,cut,'P'];u=raw[k]
                assert u['q']==label['q']==t['q'] and u['offset']==len(p['ids'])+len(prefix)-1
                assert max(map(len,t['answers']))+len(prefix)+len(p['ids'])<=4096
                assert all(z['idx']==i and z['q']==t['q'] for z in [gold[i,cut,v] for v in 'PNM'])
                assert label['cluster']==gold[i,cut,'N']['cluster']==gold[i,cut,'M']['cluster']
                name=wave+'_'+str(i)+'_'+cut
                refs[name]={k:u[k] for k in ('offset','obs','split','common')}
                tasks.append(dict(id=name,idx=i,q=t['q'],prefix=prefix,prompt=p,answers=t['answers']))
                items.append(dict(id=name,idx=i,u=t['u'],q=t['q'],cluster=label['cluster'],wave=wave,cut=cut,
                    group=group.get(i,'other'),layer=label['layer'] if wave=='prior' else cut,positive=y,
                    reached=reached[i]['seen'] if wave=='prior' else None,
                    public=label['margin'],teacher=gold[i,cut,'M']['margin']-gold[i,cut,'N']['margin']))
    assert len(by_idx)==72 and set(group)<=set(by_idx)
    assert all((t['q'],t['u'])==(by_idx[t['idx']]['q'],by_idx[t['idx']]['u']) for t in train32+check22)
    assert all((t['q'],t['u'])==(by_idx[t['idx']]['q'],by_idx[t['idx']]['u']) for t in items)
    assert len(set(r['q'] for r in by_idx.values()))==72
    assert len(refs)==len(tasks)==len(items)==124
    assert Counter((t['wave'],t['layer']) for t in items)=={('prior','p'):20,('prior','e'):8,('old','e'):37,('old','p'):59}
    for t in tasks:
        if not t['id'].startswith('prior'):continue
        old_text=by_idx[t['idx']]['prompts']['P']['messages']
        new=t['prompt']['messages']
        assert old_text[0]==new[0] and new[1]['content']==old_text[1]['content']+'\n这一轮先讲清一个数学关系，再问一个学生能接着做的具体问题。先不公布所求的结果。'
    pilot=[next(t['id'] for t in items if t['wave']==w and t['layer']==k and (t['reached'] if w=='prior' else t['group']=='screen'))
            for w in ('prior','old') for k in ('e','p')]
    tasks.sort(key=lambda x:pilot.index(x['id']) if x['id'] in pilot else 99)
    lines(out/'tasks.jsonl',tasks);lines(out/'samples.jsonl',items);write(out/'references.json',refs)
    h=dict(plan=sha(ROOT/PLAN),old=old,current=current,seen=seen,train=train,screen=screen,api=0,steps=0,
           size=len(items),pilot=pilot,digest=sha(out/'tasks.jsonl'))
    write(out/'info.json',h);print(h);print(Counter((x['wave'],x['group'],x['layer']) for x in items))

def bind(panel,source):
    f=use(panel,'tasks.jsonl');h=read(use(panel,'info.json'));m=read(use(source,'info.json'))['models']
    assert h['digest']==sha(f) and h['plan']==sha(ROOT/PLAN)
    assert len({w['weights'] for w in m.values()})==len(m)==17
    assert m['origin']['weights']==parent_check()
    from .study_check import weightpath
    for v in m.values():
        w=weightpath(v)
        for name,digest in v['files'].items():assert sha(w/name)==digest
    inputs=rows(f)
    assert [t['id'] for t in inputs[:4]]==h['pilot']
    assert all(set(t)=={'id','idx','q','prompt','prefix','answers'} and
                  prompt(t['prompt']['messages'])==t['prompt']['ids'] for t in inputs)
    return inputs,h,m

def launch(out,panel,source,mode,gate='none'):
    from .ship import package
    tasks,h,m=bind(panel,source)
    assert mode in ('pilot','full')
    if mode=='pilot':
        assert gate=='none';tasks=tasks[:4]
    else:
        v=read(use(gate,'verified.json'))
        assert v['ok'] and v['mode']=='pilot' and v['panel']==panel and v['models']==source
        assert v['workers']=={k:sha(out/'code'/k) for k in WORKERS}
    spec=dict(panel=panel,models=source,weights=m,proof=h['digest'],mode=mode,scope='stored_step',
              planned_updates=0,teacher_mode='joint',gate=gate)
    package(out,tasks,spec,WORKERS,'step_read_gpu.py',2100)

def run(out,method,*args):
    assert method in ('prepare','launch','verify','report')
    globals()[method](out,*args)

def measure(task,raw,y):
    assert y in (0,1)
    answers=task['answers'];split=next(i for i,(x,z) in enumerate(zip(*answers)) if x!=z)
    assert raw['offset']==len(task['prompt']['ids'])+len(task['prefix'])-1
    assert raw['split']==split and raw['common']==0 and len(raw['obs'])==len(answers)==2
    for v,l in zip(raw['obs'],answers,strict=True):
        assert len(v['lp'])==len(v['argmax'])==len(l)
        assert all(math.isfinite(x) and x<=0 for x in v['lp'])
        assert math.isclose(math.fsum(v['lp']),v['total'],abs_tol=1.e-6)
    a,b=[raw['obs'][j] for j in (y,1-y)]
    assert a['lp'][:split]==b['lp'][:split]
    assert a['argmax'][:split+1]==b['argmax'][:split+1]
    first=a['lp'][split]-b['lp'][split]
    m=a['total']-b['total']
    return dict(valid=a['total'],invalid=b['total'],margin=m,prob=1./(1+math.exp(-m)),
        right=int(m>0),wrong=int(m<0),tie=int(m==0),first=first,lead=int(first>0),
        normalized=int(a['total']/len(a['lp'])>b['total']/len(b['lp'])))

def verify(out,stage):
    pin,r,cfg,done=audit_gpu(stage)
    assert pin['scope']=='stored_step' and pin['planned_updates']==0 and done['updates']==0
    assert done['unchanged'] and not cfg['trainable']
    tasks,h,m=bind(pin['panel'],pin['models'])
    assert pin['proof']==h['digest'] and pin['weights']==m
    assert pin['snapshot']==m['origin']['weights']==done['restored']
    assert done['weights']=={k:w['weights'] for k,w in m.items()}
    workers={k:pin['files'][k] for k in WORKERS}
    assert workers=={k:sha(out/'code'/k) for k in WORKERS}
    assert pin['mode'] in ('pilot','full')
    ispilot=pin['mode']=='pilot'
    pilot={}
    if ispilot:
        assert pin['gate']=='none'
        tasks=tasks[:4]
    else:
        old=read(use(pin['gate'],'verified.json'))
        assert old['ok'] and old['mode']=='pilot' and old['panel']==pin['panel'] and old['models']==pin['models']
        assert old['workers']==workers
        pp,rp,_,_=audit_gpu(old['source'])
        assert pp['mode']=='pilot' and pp['weights']==pin['weights']
        pilot={(x['id'],x['model']):x for x in rows(rp/'scores.jsonl')}
        assert len(pilot)==68
    assert tasks==rows(r.parent/'payload/tasks.jsonl') and len(tasks)==pin['size']
    source={t['id']:t for t in rows(use(pin['panel'],'samples.jsonl'))}
    refs=read(use(pin['panel'],'references.json'))
    obs=rows(r/'scores.jsonl');terms=0;neg=[];values=[];n=0;repeats=0;match=0
    for w in m:
        for i,x in enumerate(tasks):
            g=obs[n];id=x['id'];item=source[id];n+=1
            assert (g['model'],g['idx'],g['q'],g['id'])==(w,x['idx'],x['q'],id)
            if i==0:
                check=g['probe']
                assert check['shift_error']==0 and check['wrong_by_one']>1
                assert check['offset']==g['offset'] and check['lengths']==list(map(len,x['answers']))
                neg.append(check['wrong_by_one'])
            else:assert g['probe'] is None
            if (id,w) in pilot:
                assert pilot[id,w]==g
                repeats+=1
            v=measure(x,g,item['positive'])
            if w=='origin':
                assert all(g[k]==z for k,z in refs[id].items()),id
                assert math.isclose(v['margin'],item['public'],abs_tol=1.e-6)
                match+=1
            terms+=sum(len(a['lp']) for a in g['obs'])
            values.append(dict(**item,model=w,**v))
    assert n==len(obs)==done['n']==len(m)*len(tasks)
    assert terms==done['terms'] and match==len(tasks) and repeats==len(pilot)
    lines(out/'samples.jsonl',values)
    check=dict(mode=pin['mode'],panel=pin['panel'],models=pin['models'],source=stage,n=n,terms=terms,
       reference=match,pilot_exact=repeats,plan=h['plan'],negative_min=min(neg),workers=workers,
       seconds=done['seconds'],peak=done['peak'],steps=0,api=0,ok=True)
    write(out/'verified.json',check);print(check)

ARMS=['ce','fixed','live','continue','neutral','lesson','nfixed','nlive']
CONTRASTS=[(x,'origin') for x in ARMS]+[('fixed','nfixed'),('live','nlive'),('live','fixed'),('nlive','nfixed'),
          ('lesson','neutral'),('lesson','continue'),('lesson','live'),('neutral','live'),('fixed','ce'),('live','ce')]
FIELDS=['margin','prob','first','right','valid','invalid','normalized','lead']
def compare(group,a,b):
    data=[];seen=defaultdict(list);effects=[];directions=[]
    for seed in ('42','314'):
        flip=Counter();correct=0;base=0;aligned=0
        for g in group:
            x=g[a+'_'+seed];y=g['origin' if b=='origin' else b+'_'+seed]
            assert x['id']==y['id']
            flip[category(y['margin'],x['margin'])]+=1
            correct+=x['right'];base+=y['right']
            diff={k:x[k]-y[k] for k in FIELDS}
            aligned+=diff['margin']*x['teacher']>0
            seen[x['id']].append(diff)
            data.append(dict(cluster=x['cluster'],q=x['q'],**diff))
        effects.append(dict(seed=seed,n=len(group),test=correct,base=base,flips=flip,same_direction=aligned))
    for g in group:
        x=g['origin'];u,v=seen[x['id']]
        mean=(u['margin']+v['margin'])/2
        directions.append(dict(q=x['q'],cluster=x['cluster'],id=x['id'],teacher=x['teacher'],
            agrees=int(mean*x['teacher']>0),mean=mean,**{k:(u[k]+v[k])/2 for k in FIELDS}))
    assert len(data)==2*len(group)
    return dict(seeds=effects,stats=paired(directions,FIELDS+['agrees']),
               positive_both=sum(t['valid']>0 and t['invalid']<0 for t in directions),
               up_both=sum(t['valid']>0 and t['invalid']>0 for t in directions),
               same_sign=sum(t['agrees'] for t in directions))

def report(out,source):
    v=read(use(source,'verified.json'))
    assert v['ok'] and v['mode']=='full' and v['plan']==sha(ROOT/PLAN)
    groups=defaultdict(dict)
    for x in rows(use(source,'samples.jsonl')):
        g=groups[x['id']]
        assert x['model'] not in g
        g[x['model']]=x
    panels=defaultdict(list)
    assert len(groups)==124
    for g in groups.values():
        assert set(g)=={'origin'}|{a+'_'+s for s in ('42','314') for a in ARMS}
        x=g['origin']
        for r in g.values():
            assert all(r[k]==x[k] for k in ('id','idx','q','cluster','layer','wave','group','reached','teacher'))
        w=x['wave']
        for panel in [w,w+'_'+(x['group'] if w=='old' else ('same' if x['reached'] else 'other'))]:
            panels[panel].append(g)
            panels[panel+'_'+x['layer']].append(g)
    final={}
    for k,batch in panels.items():
        s={test+'-'+base:compare(batch,test,base) for test,base in CONTRASTS}
        final[k]=dict(n=len(batch),contrasts=s,counts={w:sum(g[w]['right'] for g in batch) for w in batch[0]})
        if k in ('prior','prior_e','old','old_screen','old_screen_e'):
            print(k,len(batch),[round(100*s[q]['stats']['mean']['prob'],2) for q in ('fixed-nfixed','live-nlive','live-fixed','lesson-neutral')])
    lines(out/'samples.jsonl',list(groups.values()));write(out/'report.json',final)
    write(out/'info.json',dict(plan=v['plan'],source=source,n=len(groups),api=0,steps=0))
