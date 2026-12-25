"""Single-position replay. Do not use these logits to select a development response."""
from .common import *
from .binding import request_id,message_hash,decision,candidates
from .cohort import PRE
from .panels import sample,save_task,encode,encoder,panel_arm
from .turns import config,to_turn
import math
CONTRACT=NEW/'动作位置复核约定.md'
def design():return dict(**config('turn'),position=sha(__file__),precommit=sha(CONTRACT))
def codes(m,y,turn,v,code):
    h0='A先问，H先给关系再问，U暂不判断先澄清。'
    h1='H先问，A先给关系再问，U暂不判断先澄清。'
    h2='H先给关系再问，A先问，U暂不判断先澄清。'
    p0='P借做对的旧题，R回顾错题，B只比较，N不引用。'
    p1='R借做对的旧题，P回顾错题，B只比较，N不引用。'
    # Take the observed preceding messages literally; change only the declared definition or cue.
    out=[dict(x) for x in m]
    if turn==0:
        semantic='AHU';lexical='AHU';order='AHU'
        if v in ('swap','order'):
            assert out[1]['content'].count(h0)==1
            out[1]['content']=out[1]['content'].replace(h0,h1 if v=='swap' else h2)
            if v=='swap':lexical='HAU'
            else:order='HAU'
    else:
        assert turn==3 and code in ('K','V','X')
        semantic='PRBN';lexical='PRBN';order='PRBN'
        if v=='swap':
            for j in (1,len(out)-1):
                assert out[j]['content'].count(p0)==1
                out[j]['content']=out[j]['content'].replace(p0,p1)
            lexical='RPBN'
        if v in ('echo','attention'):
            line='上轮选择了'+code+'。'
            if v=='echo':
                line+=('当前没有选中任何旧题。' if y is None else ('旧题记录是“对”。' if y else '旧题记录是“错”。'))
            else:line+='请再次核对上面的记录。'
            out[-1]['content']=line+'\n'+out[-1]['content']
    return out,semantic,lexical,order
def construct(mode,g,base):
    assert mode=='math'
    meta=load(pin(base,root=NEW));assert meta['design']==config('turn') and meta['checked']
    assert meta['mode']=='turn' and meta['split']==g[0]['split']
    plans={(t['u'],t['condition']):t for t in rows(pin(base,'samples.jsonl',NEW))}
    f=NEW/meta['gpu']/'result/answers.jsonl'
    assert sha(f)==load(pin(meta['gpu'],root=NEW))['hashes']['result/answers.jsonl']
    raw={t['key']:t for t in rows(f)}
    roster=[];jobs={}
    for t in g:
        u=t['u']
        for arm in ['own','low','high']:
            src=plans[u,arm];true=raw[src['key']]
            assert src['receipt']==message_hash([request_id(t,arm),src['key']])
            first,follow=to_turn(panel_arm(t,arm));plan=src['choice']
            assert first and public_ids(encoder(),first)==true['trace'][0]['ids']
            def submit(m,turn,v,collection,code=None,y=None):
                chat,semantic,lexical,order=codes(m,y,turn,v,code)
                ids=public_ids(encoder(),chat)
                if collection!='fixed' and v=='original':assert ids==true['trace'][turn]['ids']
                letters='AHU' if turn==0 else 'PRBN'
                keys=[]
                for pair in (letters[:2],letters[2:] if turn else 'UA'):
                    texts=[a+'\n' for a in pair]
                    alts=[encode(s)+[151645] for s in texts]
                    assert all(a==encode(x)+[198,151645] and len(a)==3 for a,x in zip(alts,pair))
                    k=save_task(jobs,dict(messages=chat,plan_tokens=[],tail='',ids=ids,texts=texts,alternatives=alts))
                    keys.append(k)
                roster.append(dict(u=u,q=t['q'],arm=arm,turn=turn,collection=collection,variant=v,prior=plan,code=code,
                      truth=y,semantic=semantic,lexical=lexical,order=order,length=len(ids),jobs=keys,previous=src['key']))
            for v in ('original','swap','order'):submit(first,0,v,'help')
            if arm!='own':continue
            mapping=dict(candidates(t,arm))
            for category,code in [('own',plan[2])]+[('fixed',k) for k in mapping]:
                if code=='X':y=None
                else:y=mapping[code]['event']['y']
                m=first[:]
                for j,v in enumerate(plan[:2]+code):
                    m+=[dict(role='assistant',content=v),dict(role='user',content=follow[j])]
                for condition in ('original','swap','attention','echo'):submit(m,3,condition,category,code,y)
                assert roster[-1]['length']==roster[-2]['length']
    return roster,jobs
def panel(out,split,gate,base):
    group=sample(split,gate);roster,jobs=construct('math',group,base)
    dump(out/'samples.jsonl',roster);dump(out/'tasks.jsonl',jobs.values())
    assert all(len(z['ids'])<2048 for z in jobs.values())
    write(out/'verified.json',dict(mode='math',extension='position',gate=gate,params=[base],split=split,design=design(),
          plan=sha(PRE),worker=sha(HERE/'worker.py'),n=len(roster),people=len(group),unique=len(jobs),
          tasks=sha(out/'tasks.jsonl'),api=0,updates=0))
    print('queries',len(roster),'unique pairs',len(jobs),'types',Counter(t['collection'] for t in roster))
def audit(out,gpu):
    from .receipt import receive
    info,g,roster,tasks,answers=receive(gpu)
    assert info['design']==design() and info['extension']=='position'
    users={t['u']:t for t in g};results=[]
    cfg=load(pin(info['params'][0],root=NEW))
    origin={r['key']:r for r in rows(NEW/cfg['gpu']/'result/answers.jsonl')}
    used=set()
    for t in roster:
        logp={};logits={}
        for k in t['jobs']:
            src=tasks[k];a=answers[k];used.add(k)
            assert src['ids']==a['ids'] and t['length']==len(a['ids'])
            assert a['tokens']==src['alternatives'] and a['first']==0
            assert a['start_logit']==len(a['ids'])-1 and a['last_logit']==len(a['ids'])+1
            assert abs(a['logp'][0][0]-a['logp'][1][0]-a['first_logits'][0]+a['first_logits'][1])<1.e-4
            for j,word in enumerate(src['texts']):
                c=word[0];s=a['first_logits'][j];p=a['logp'][j][0]
                assert p<=0 and math.isfinite(p) and math.isfinite(s)
                if c in logp:assert abs(logp[c]-p)<1.e-5 and abs(logits[c]-s)<1.e-5
                logits[c]=s;logp[c]=p
        assert set(logp)==set(t['semantic']) and sum(math.exp(v) for v in logp.values())<1.00001
        assert max(logits[k]-logp[k] for k in logp)-min(logits[k]-logp[k] for k in logp)<.0001
        ranks=sorted(logp,key=logp.get,reverse=True)
        choice=ranks[0];gap=logp[choice]-logp[ranks[1]]
        actual=t['semantic'][t['lexical'].index(choice)]
        row=dict(**t,surface=choice,meaning=actual,position=t['order'].index(actual),
             gap=gap,near=gap<=.250001,logp=logp,mass=sum(math.exp(v) for v in logp.values()))
        if t['turn']==3:
            person=users[t['u']];on=t['prior'][:2]+t['code']+actual+t['prior'][4]
            z=decision(person,'own',on,request_id(person,'own'))
            row.update(adapted=on,gate=z['status'],event=z['event']['i'] if z['event'] else None,
                 strong=actual==('N' if t['truth']==None else 'P' if t['truth'] else 'R'))
            assert (z['event']!=None)==(t['truth']!=None and (actual=='B' or row['strong']))
        if t['collection']!='fixed' and t['variant']=='original':
            x=origin[t['previous']]['trace'][t['turn']]
            assert x['choice']==t['prior'][t['turn']]
            change=max(abs(logits[c]-v) for c,v in zip(t['semantic'],x['logits'],strict=True))
            row.update(replay_change=x['choice']!=actual,max_diff=change)
            assert change<1.25
        results.append(row)
    assert used==set(tasks)
    dump(out/'samples.jsonl',results)
    repeated=[t for t in results if 'max_diff' in t]
    stats=dict(replayed=len(repeated),changed=sum(t['replay_change'] for t in repeated),
         max_diff=max(t['max_diff'] for t in repeated),positions=len(results),unique_inputs=len(tasks)//2)
    write(out/'verified.json',dict(**info,checked=True,gpu=gpu,audit=stats,receipt=sha(pin(gpu,root=NEW))))
    print(stats)
def run(out,mode,*args):{'panel':panel,'audit':audit}[mode](out,*args)
