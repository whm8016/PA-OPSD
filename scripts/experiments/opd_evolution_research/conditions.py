"""Only the user message of the teacher changes. Exact length matching incl. template."""
from .common import *
from collections import Counter
from itertools import cycle
import numpy as np
from scipy.optimize import linear_sum_assignment

GUARD='以下是备课材料，仅供核对当前题。先核实数量关系。若前文说错，请明确改正，已经讲对的步骤应当保留。只给一个有依据的下一步，不代答。'
PAD='资料封面采用素色纸张。文件放在档案室的木柜内。封套边缘印有浅灰色横线。页面用白纸印制。文档从左向右排版。'
def attach(public,s):
    return [dict(public[0]),dict(public[1],content=public[1]['content']+'\n'+GUARD+'\n'+s)]
def fill(public,x,tokens):
    # Pad in ordinary language, without any numeric hints, never cut a multibyte token.
    start=x+'\n' if x else ''
    diff=tokens-len(prompt(attach(public,start)))
    assert diff>=0,diff
    filler=encode(PAD*4)
    for k in range(min(len(filler),diff+3),max(-1,diff-20),-1):
        tail=decode(filler[:k])
        if '\ufffd' in tail:continue
        t=attach(public,start+tail)
        if len(prompt(t))==tokens:return t
    raise AssertionError((diff,x))
def views(public,math,wrong):
    core=max(len(prompt(attach(public,x+'\n'))) for x in [math,wrong])+3
    group={'P':public,'N':fill(public,'',core),'M':fill(public,math,core),'S':fill(public,wrong,core)}
    assert all(len(prompt(group[k]))==core for k in 'NMS')
    assert len({hashstr(str(v)) for v in group.values()})==4
    return group
def assign(ex):
    lens=[len(encode(a['annotation']['note'])) for a in ex]
    feasible=lambda x,y: (x['cluster']!=y['cluster'] and x['annotation']['family']!=y['annotation']['family']
        and y['q'] not in {v['q'] for v in x['history']} and x['u']!=y['u'])
    cost=np.array([[abs(n-m) if feasible(a,b) else 1.e6 for m,b in zip(lens,ex)] for n,a in zip(lens,ex)])
    i,j=linear_sum_assignment(cost)
    assert np.max(cost[i,j])<1.e5
    return {x['idx']:ex[k] for x,k in zip(ex,j)}
def case(a,b):
    label=a['annotation']
    group=views(a['public'],label['note'],b['annotation']['note'])
    prompts={k:dict(messages=chat,ids=prompt(chat)) for k,chat in group.items()}
    assert prompts['P']['ids']==a['prompt']
    for k,v in group.items():
        assert all(label[z] not in str(v) for z in ('valid','invalid'))
        assert v[0]==a['public'][0] and v[1]['content'].startswith(a['public'][1]['content'])
    ys=[encode('再核对一下，'+label[k]) for k in ['valid','invalid']]
    # Scramble storage order too. Neither candidate is part of any prompt.
    rng=int(hashstr('q1218/'+a['q'])[:8],16)%2
    if rng:ys.reverse()
    return dict(idx=a['idx'],q=a['q'],u=a['u'],source=a['draft_index'],donor=b['q'],positive=rng,
        prompts=prompts,answers=ys,cuts={k:x['ids'] for k,x in a['prefixes'].items()})
def run(out,bank):
    obs=rows(use(bank,'observations.jsonl'))
    donor=assign(obs)
    tasks=[case(x,donor[x['idx']]) for x in obs]
    meta=[]
    for r in tasks:
        lengths={k:len(v['ids']) for k,v in r['prompts'].items()}
        sizes=list(map(len,r['answers']))
        ll=max(lengths.values())+max(map(len,r['cuts'].values()))+max(sizes)
        assert ll<4096
        meta.append(dict(idx=r['idx'],q=r['q'],u=r['u'],donor=r['donor'],lengths=lengths,choices=sizes,
                    ncuts=len(r['cuts']),maximum=ll))
    # Pilot includes both prefix strata, different lengths and the longest message.
    pilot=list(dict.fromkeys([max(meta,key=lambda x:x['maximum'])['idx'],0,1,4,10]))
    tasks=sorted(tasks,key=lambda t:pilot.index(t['idx']) if t['idx'] in pilot else 100+t['idx'])
    write(out/'info.json',dict(obs=sha(use(bank,'observations.jsonl')),bank=bank,pilot=pilot,maximum=max(r['maximum'] for r in meta),
          n=len(tasks),positions=sum((len(r['answers'][0])+len(r['answers'][1]))*len(r['cuts'])*4 for r in tasks)))
    lines(out/'samples.jsonl',meta);lines(out/'tasks.jsonl',tasks)
    print(read(out/'info.json'))
