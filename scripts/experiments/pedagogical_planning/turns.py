"""A separate, training-triggered multi-turn extension. No access to scores, labels, or solutions."""
from .common import *
from .binding import *
from .cohort import PRE
from .panels import encoder,encode,sample,read_plans,design,save_task,panel_arm,plan_jobs
import numpy as np
REASON=NEW/'逐项输出补充约定.md'
EXPOSURE=NEW/'补充引用对照.md'
def config(mode):
    return dict(**design(mode),turn_worker=sha(HERE/'turn_worker.py'),turns=sha(__file__),reason=sha(REASON),exposure=sha(EXPOSURE))
def to_turn(raw):
    first=raw['messages'][1]['content']
    intro='依次选以下五项，按顺序输出五个大写字母。'
    a,opts=first.split(intro+'\n')
    parts=opts.splitlines()
    assert len(parts)==5
    msg=[raw['messages'][0],dict(role='user',content=a+'分五轮依次选以下五项，每轮只输出该项的一个大写字母。\n'+opts+
                 '\n这一轮只选帮助。只答一个大写字母。')]
    follow=['这一轮只选'+v+'只答一个大写字母。' for v in parts[1:]]
    assert len(follow)==4 and all(i['content'] for i in msg)
    return msg,follow
def turn_jobs(g,base):
    old=read_plans(g,base)
    samples,tasks=plan_jobs(g)
    jobs={};roster=[]
    for s in samples:
        r=old[s['u'],s['condition']]
        assert s['key']==r['key'] and s['mapping']==r['mapping'] and s['receipt']==r['receipt']
        a=tasks[s['key']]
        first,follow=to_turn(a)
        v=dict(messages=first,ids=public_ids(encoder(),first),followup=follow,options=a['options'],letters=a['letters'],
           baseline=a['messages'],baseline_ids=a['ids'],emitted=r['tokens'])
        assert len(v['ids'])<1024 and all(len(encode(u))<512 for u in follow)
        k=save_task(jobs,v)
        roster.append(dict(**{i:s[i] for i in ['u','q','condition','mapping']},key=k,
            baseline=s['key'],receipt=message_hash([s['receipt'],k])))
    assert len(jobs)==len(tasks)
    return roster,jobs
def combine(g,source):
    cfg=load(pin(source,root=NEW))
    assert cfg['checked'] and cfg['mode']=='turn' and cfg['split']==g[0]['split'] and cfg['design']==config('turn')
    plans={(m['u'],m['condition']):m for m in rows(pin(source,'samples.jsonl',NEW))}
    jobs={};roster=[]
    def add(m):
        return save_task(jobs,dict(messages=m,ids=public_ids(encoder(),m)))
    for t in g:
        for a in ('own','total','other','none','low','high'):
            x=plans[t['u'],a];plan=x['choice']
            h=request_id(t,a)
            assert x['receipt']==message_hash([h,x['key']])
            link=decision(t,a,plan,h);assert link==x['link']
            body=add(math_input(t,plan))
            intro=add(intro_input(t,plan,link)) if a=='own' and link['status']=='accepted' else None
            roster.append(dict(u=t['u'],q=t['q'],condition=a,key=body,intro=intro,plan=plan,link=link))
            if a!='own':continue
            for code,c in candidates(t,a):
                move='P' if c['event']['y']==1 else 'R'
                fixed=plan[:2]+code+move+plan[4]
                ref=decision(t,'own',fixed,h)
                assert ref['event']==c['event'] and ref['status']=='accepted'
                assert body==add(math_input(t,fixed))
                label=add(intro_input(t,fixed,ref))
                roster.append(dict(u=t['u'],q=t['q'],condition='fixed_'+code,key=body,intro=label,plan=fixed,link=ref))
    return roster,jobs
def construct(mode,g,source):
    fn={'turn':turn_jobs,'speech':combine}[mode]
    return fn(g,source)
def panel(out,mode,split,gate,source):
    g=sample(split,gate)
    roster,jobs=construct(mode,g,source)
    assert set(x['key'] for x in roster)|{x['intro'] for x in roster if x.get('intro')}==set(jobs)
    assert len(roster)==(len(g)*8 if mode=='turn' else len(g)*6+sum(len(t['candidates']) for t in g))
    dump(out/'samples.jsonl',roster)
    dump(out/'tasks.jsonl',jobs.values())
    meta=dict(extension='multi_turn',mode=mode,split=split,gate=gate,params=[source],design=config(mode),
      plan=sha(PRE),worker=sha(HERE/'worker.py'),n=len(roster),unique=len(jobs),people=len(g),
      max_prompt=max(len(x['ids']) for x in jobs.values()),tasks=sha(out/'tasks.jsonl'),
      conditions=Counter(x['condition'] for x in roster),api=0,updates=0)
    write(out/'verified.json',meta)
    print('verified',mode,split,meta['n'],len(jobs),meta['max_prompt'],meta['conditions'])
def changed(v,w):
    gap=float(sorted(v)[-1]-sorted(v)[-2])
    alt=np.array(w);err=float(np.abs(np.array(v)-alt).max())
    assert np.isfinite(err) and err<1.25
    return dict(gap=gap,near=gap<=.25,flip=bool(np.argmax(v)!=np.argmax(w)),error=err)
def trace(out,g,roster,tasks,answers,base):
    from .receipt import softmax
    source=load(pin(base,root=NEW))
    raw={x['key']:x for x in rows(NEW/source['gpu']/'result/answers.jsonl')}
    assert sha(NEW/source['gpu']/'result/answers.jsonl')==load(NEW/source['gpu']/'result/done.json')['output']
    mapper={x['key']:x['baseline'] for x in roster};verified={}
    checks=[]
    for k,x in tasks.items():
        m=x['messages'][:];a=answers[k];orig=raw[mapper[k]]
        assert a['ids']==public_ids(encoder(),m) and orig['tokens']==x['emitted']
        assert len(a['trace'])==len(a['choice'])==len(a['tokens'])==len(a['baseline'])==len(a['reforced'])==5
        assert a['choice']==encoder().decode(a['tokens'],skip_special_tokens=False)
        proba=[];ok=[];mass=[];tests=[]
        for i,z in enumerate(a['trace']):
            if i:
                m+=[dict(role='assistant',content=a['choice'][i-1]),dict(role='user',content=x['followup'][i-1])]
            assert z['ids']==public_ids(encoder(),m) and z['position']==len(z['ids'])-1
            assert z['options']==x['options'][i] and z['arg']==a['tokens'][i] and z['choice']==a['choice'][i]
            assert len(z['logits'])==len(z['options']) and 0<=z['mass']<=1.00001
            j=np.argmax(z['logits'])
            assert x['letters'][i][j]==a['choice'][i] and z['arg']==z['options'][j]
            proba.append(dict(zip(x['letters'][i],softmax(z['logits']))));ok.append(z['top'] in z['options']);mass.append(z['mass'])
            r=changed(z['logits'],a['reforced'][i]);assert abs(z['gap']-r['gap'])<.0001
            ref=changed(orig['trace'][i]['logits'],a['baseline'][i])
            tests.append(dict(multi=r,single=ref))
            checks.append(dict(key=k,j=i,multi=r,single=ref))
        verified[k]=dict(choice=a['choice'],prob=proba,legal_top=ok,legal_mass=mass,tokens=a['tokens'],tests=tests)
    people={x['u']:x for x in g};data=[]
    for t in roster:
        p=people[t['u']];arm=t['condition'];h=request_id(p,arm)
        assert message_hash([h,t['key']])==t['receipt']
        attr=verified[t['key']]
        link=decision(p,arm,attr['choice'],h)
        if arm=='none':assert link['event'] is None and not link['fact']
        data.append(dict(**t,**attr,link=link,proposed_event=t['mapping'].get(attr['choice'][2])))
    stats=dict(positions=len(checks),longest=max(len(y['ids']) for a in answers.values() for y in a['trace']),
        unique_free_top_in_syntax=dict(zip(SLOT,np.array([x['legal_top'] for x in verified.values()]).sum(0).tolist())),
        unique_mean_mass=dict(zip(SLOT,np.array([x['legal_mass'] for x in verified.values()]).mean(0).tolist())))
    for k in ('multi','single'):
        s=[t[k] for t in checks]
        stats[k]=dict(near=sum(t['near'] for t in s),flips=sum(t['flip'] for t in s),
            stable_flips=sum(t['flip'] and not t['near'] for t in s),max_diff=max(t['error'] for t in s))
    dump(out/'replay.jsonl',checks)
    print(stats)
    return data,stats
def audit(out,gpu):
    from .receipt import receive,speech
    info,g,roster,tasks,answers=receive(gpu)
    assert info['extension']=='multi_turn' and info['design']==config(info['mode'])
    if info['mode']=='turn':
        assert sha(NEW/gpu/'payload/turn_worker.py')==config('turn')['turn_worker']
        data,stats=trace(out,g,roster,tasks,answers,*info['params'])
    else:data,stats=speech(out,roster,tasks,answers,g)
    assert len(data)==info['n']
    dump(out/'samples.jsonl',data)
    write(out/'verified.json',dict(**info,checked=True,gpu=gpu,audit=stats,receipt=sha(pin(gpu,root=NEW))))
def run(out,mode,*params):return {'panel':panel,'audit':audit}[mode](out,*params)
