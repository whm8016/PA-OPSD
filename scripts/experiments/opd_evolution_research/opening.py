"""Teacher quality screen at the start of a real LongTutor reply. Fixed public instruction."""
from .common import *
from .conditions import attach,fill,GUARD
ASK='这一轮先讲清一个数学关系，再问一个学生能接着做的具体问题。先不公布所求的结果。'
def public(base):
    assert ASK not in str(base)
    return [dict(base[0]),dict(base[1],content=base[1]['content']+'\n'+ASK)]
def arm(group):
    return {k:dict(ids=prompt(v),messages=v) for k,v in group.items()}
def context(x):
    p=public(x['public']);note=x['annotation']['note']
    length=len(prompt(attach(p,note)))
    views=arm(dict(P=p,N=fill(p,'',length),M=attach(p,note)))
    assert len(views['N']['ids'])==len(views['M']['ids']) and GUARD not in str(p)
    assert all((note in v['messages'][1]['content'])==(a=='M') for a,v in views.items())
    assert all(len(v['ids'])+96<4096 for v in views.values())
    return dict(idx=x['idx'],q=x['q'],u=x['u'],k='empty',prefix=[],prompts=views)
def run(out,roles):
    info=read(use(roles,'info.json'))
    tasks=[context(x) for x in rows(use(info['bank'],'observations.jsonl')) if x['idx'] in info['fit']]
    assert len(tasks)==32 and sorted(t['idx'] for t in tasks)==info['fit']
    tasks.sort(key=lambda t:-len(t['prompts']['M']['ids']))
    lines(out/'tasks.jsonl',tasks)
    lines(out/'samples.jsonl',[dict(idx=t['idx'],q=t['q'],u=t['u'],n={a:len(v['ids']) for a,v in t['prompts'].items()}) for t in tasks])
    plan=dict(roles=roles,scope='opening',conditions=list('PNM'),length=96,batch=8,penalty=1.,planned_updates=0,
                   instruction=ASK,bank=info['bank'],pre=sha(ROOT/'首步生成核验.md'))
    write(out/'info.json',plan);print(plan)
