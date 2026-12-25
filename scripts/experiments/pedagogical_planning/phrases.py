"""Exact same input, two legal output spellings compared by full conditional probability."""
from .common import *
from . import fresh
from .binding import normalize,message_hash
from .events import bank,key
from .release_binding import Binder,LATEST
from .structure import group as approved
from .panels import encoder,encode,save_task,PRE
from functools import lru_cache
CONTRACT=NEW/'中文选项约定.md'
VIEWS=('base','swap','order','words')
SLOTS={'help':'AHU','use':'PRBN'}
CONTENT={
   'help':(('先让学生自己试。','先给出关键关系。','先问困难在哪里。'),
           ('请学生自己想。','给学生小提示。','问学生哪里难。')),
   'use':(('参考答对过的题。','回顾答错过的题。','只比较两题的关系。','这次不引用旧题。'),
          ('提及答对的经历。','提及答错的经历。','只比较题目关系。','不提历史记录。'))}
def design():
    return {**{f:sha(HERE/(f+'.py')) for f in ('phrases','fresh','release_binding','panels','structure','events','worker','receipt','binding')},
      'release':fresh.DIGEST,'protocol':sha(CONTRACT)}
@lru_cache(maxsize=1)
def binder():return Binder(fresh.package()[1],version=LATEST)
def group(split,gate):
    cfg=load(pin(gate,root=NEW))
    assert cfg['release']==fresh.DIGEST and cfg['states']==700
    assert all(sha(HERE/(k+'.py'))==v for k,v in cfg['code'].items())
    g=approved(split,cfg['source'])
    if split=='train':
        options=[t for t in rows(pin(cfg['source'],'samples.jsonl',NEW)) if t['split']=='train' and t['q']=='2288']
        for y in [1,0]:
            keep=[x for x in options if [e.correct for _,e in binder().offer(*key(x)).cards]==[y]]
            g.append(min(keep,key=lambda x:x['u']))
        assert len({t['u'] for t in g})==len(g)==8
    else:assert split=='dev' and len(g)==19
    assert all(t['split']==split and t['covered'] for t in g)
    return g
def reference(t,policy):
    _,store=fresh.package();data=store.facts(*key(t),version=LATEST)
    total=data['overall']['batch_correct_rate'];recent=data['recent3']['batch_correct_rate']
    assert total is not None and recent is not None
    vals=dict(total=total,recent=recent,low=.25,high=.90)
    if t['split']=='dev':
        p=policy[t['u']]
        assert p['q']==t['q'] and p['t']==t['t']
        assert abs(p['score']['total']-total)<1e-8
        vals.update(own=p['score']['own'],other=p['score']['other'])
    assert all(0<=a<=1 for a in vals.values())
    return vals
def variants(slot,v):
    assert v in VIEWS
    original=SLOTS[slot];codes=original
    texts=CONTENT[slot][v=='words']
    if v=='swap':codes=codes[1::-1]+codes[2:]
    order=original[1::-1]+original[2:] if v=='order' else original
    options={k:dict(short=c+'。',long=s) for k,c,s in zip(original,codes,texts,strict=True)}
    block='\n'.join(options[k]['short']+'｜'+options[k]['long'] for k in order)
    return options,block,order
def prompt(body,slot,detail,v):
    options,block,order=variants(slot,v)
    instruction=('选这一轮的帮助程度。两个数只用于备课，越高通常越可先让学生自己想。'
        if slot=='help' else '选这一轮怎样使用这条记录。问号表示正误不明。没有记录就不要引用。')
    m=[dict(role='system',content='你是小学数学导师。当前题学生已经答错。只选择下一步教学动作，不做解答，不猜学生的解题过程。'),
       dict(role='user',content='当前题：'+normalize(body)+'\n'+detail+'\n'+instruction+
            '\n以下每行是同一动作的简写和完整写法。请选择一项，只输出它的简写或完整写法，含句号，不要解释。\n'+block)]
    return m,options,order
def card_text(entry,hide=False):
    if not entry:return '没有可用的旧题记录。'
    return '有一条本人旧题记录。'+entry.bridge+'那次初答的结果是【'+('？' if hide else '对' if entry.correct else '错')+'】。'
def tasks_for(messages,options,slot,jobs):
    ids=public_ids(encoder(),messages)
    assert len(ids)<1024
    out=dict()
    letters=SLOTS[slot]
    for style in ('short','long'):
        seq={k:encode(z[style])+[151645] for k,z in options.items()}
        n=len(seq[letters[0]])
        assert len(set(map(len,seq.values())))==1 and n>=3
        assert all(a[-2:]==[1773,151645] for a in seq.values())
        pairs=[]
        for pair in [letters[:2],letters[2:] if len(letters)==4 else letters[2]+letters[0]]:
            txt=[options[k][style] for k in pair]
            tok=[seq[k] for k in pair]
            order=save_task(jobs,dict(messages=messages,ids=ids,plan_tokens=[],tail='',texts=txt,alternatives=tok))
            pairs.append([pair,order])
        out[style]=pairs
    return ids,out
def construct(mode,g):
    assert mode=='math'
    jobs={};roster=[]
    policy={} if g[0]['split']=='train' else {p['u']:p for p in frozen()}
    for t in g:
        args=key(t);offer=binder().offer(*args)
        assert len(offer.cards)<=1
        body=bank()[t['q']]['body']
        card=offer.cards[0][1] if offer.cards else None
        vals=reference(t,policy)
        for slot in ('help','use'):
            details=({k:'总体参考值%.4f，决策参考值%.4f。'%(vals['total'],value) for k,value in vals.items()}
                 if slot=='help' else dict(own=card_text(card),hidden=card_text(card,True),none=card_text(None)))
            for v in VIEWS:
                mask={}
                for arm,value in details.items():
                    chat,opts,order=prompt(body,slot,value,v)
                    assert args[0] not in str(chat) and args[2] not in str(chat)
                    ids,parts=tasks_for(chat,opts,slot,jobs)
                    mask[arm]=ids
                    receipt=offer.tag if arm!='none' else binder().offer(*args,'none').tag
                    roster.append(dict(u=t['u'],q=t['q'],image=t['image'],which=slot,view=v,order=order,condition=arm,
                        receipt=receipt,detail=value,options=opts,ids=message_hash(ids),length=len(ids),jobs=parts,
                        outcome=(card.correct if slot=='use' and arm!='none' and card else None)))
                if slot=='use':
                    assert sum(x!=y for x,y in zip(mask['own'],mask['hidden'],strict=True))==int(card!=None)
                    assert (mask['none']==mask['own'])==(card==None)
                else:assert len(set(map(len,mask.values())))==1
    return roster,jobs
def panel(out,split,gate):
    g=group(split,gate);roster,jobs=construct('math',g)
    dump(out/'samples.jsonl',roster);dump(out/'tasks.jsonl',jobs.values())
    spec=dict(mode='math',extension='phrases',gate=gate,params=[],split=split,design=design(),plan=sha(PRE),worker=sha(HERE/'worker.py'),
       n=len(roster),people=len(g),unique=len(jobs),tasks=sha(out/'tasks.jsonl'),api=0,updates=0,
       prompts=len({t['ids'] for t in roster}),max_input=max(t['length'] for t in roster))
    assert spec['unique']==spec['prompts']*4
    write(out/'verified.json',spec)
    print(split,len(g),'cases',spec['n'],'prompts',spec['prompts'],'paired jobs',spec['unique'],'max tokens',spec['max_input'])
def run(out,split,gate):panel(out,split,gate)
