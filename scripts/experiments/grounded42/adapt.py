"""Build controls and transfer error-specific advice from earlier training samples only."""
from collections import Counter,defaultdict
from itertools import product
from . import J,R,SRC,sha,read,dump,lines,rows,fixture,card,qid
from .targets import guides,extend
from ..tutor_harness20.design import ids,encode

E=R/'experience01'
CONDITIONS=('clean','math','state','shuffled','checked','general','evolve')
TIPS={
    '掌握':'不能把答对说成已掌握某个方法。只描述题目本身，再问学生想从哪一步开始。',
    '过程':'答题记录没有操作步骤和速度。把解法写成现在的建议，别说学生当时怎么做。',
    '正误':'先核对旧题的正误。答错的题也可以用来对比条件，别把这次旧记录说成答对过。',
    '题干':'没找到能用的旧题时，从本题条件开始。不要虚设旧题、编号或过去的学习经历。'}
GEN='先读题目，把条件说清楚，再给出能让学生动笔回答的问题，保持语气自然简洁。'
LABEL='备课提醒\n'
def neutral(hint):
    goal=len(ids(LABEL+hint))
    if hint==GEN:return GEN
    choices=product(('先读题目，','仔细读题，','请先仔细读题，','先读清题意，','先看题，'),
        ('把条件说清楚，','把问题说清楚，','把题里的条件和问题说清楚，','说清要解决的问题，'),
        ('再给出能让学生动笔回答的问题，','提出一个学生可以动笔回答的问题，','再请学生尝试作答，','接着提问，'),
        ('保持语气自然简洁。','语气自然。','语气亲切自然，表达清楚简洁。','让学生有时间思考。'))
    return next(s for p in choices if len(ids(LABEL+(s:=''.join(p))))==goal)

def situation(v):
    return '空' if not v['selected'] else '对' if v['selected']['success'] else '错'

def collect(matches,g):
    fp=J/'b02/result/rollouts.jsonl'
    assert sha(fp)==read(J/'b02/returned.json')['files']['result/rollouts.jsonl']=='ef62ca0262b13816cc806e0d31c951e6b45f080542652db3f94e6854b665b27e'
    old=rows(fp)
    seen=set();out=[]
    for line in (SRC/'risks.tsv').read_text('utf8').splitlines():
        i,kind,quote,why=line.split('\t');i=int(i)
        x=matches[i-1];s=old[i-1]
        assert x['id']==s['id'] and x['i']==i and i not in seen and kind in TIPS and quote in s['response']
        seen.add(i)
        out.append(dict(i=i,id=x['id'],q=x['q'],cluster=x['cluster'],topic=g[x['q']][0],
            cond=situation(x),kind=kind,quote=quote,reason=why,src=sha(fp)))
    assert len(seen)==63
    return out

def choose(x,sources,g):
    avail=defaultdict(list)
    for d in sources:
        if (d['cond']==situation(x) and d['id'].split('|')[0]!=x['id'].split('|')[0] and
            d['q']!=x['q'] and d['cluster']!=x['cluster'] and d['topic']!=g[x['q']][0]):
            avail[d['kind']].append(d)
    order={'空':['题干','过程','掌握'],'对':['过程','掌握'],'错':['正误','过程','掌握']}[situation(x)]
    count={k:len({y['cluster'] for y in avail[k]}) for k in order}
    if situation(x)=='对':order.sort(key=lambda k:-count[k])
    selected=next((k for k in order if count[k]>=2),None)
    return dict(reason=selected or '一般',count=count,sources=[d['i'] for d in avail[selected]],
             hint=TIPS.get(selected,GEN),control=neutral(TIPS.get(selected,GEN)))

def revised(x,m):
    before=x['teacher'][1]['content']
    left,section=before.rsplit('历史事实只以学情记录为准。',1)
    removed,after=section.split('保留清楚的数学解释',1)
    assert '从中选' in removed or '禁止称赞' in removed
    pick=m['selected']
    if not pick:
        instruction='未核准可用的联系。直接从本题提问，省略旧题和评价。'
    else:
        sign='正确' if pick['success'] else '错误'
        assert pick['prior'] in card(x)['可引用历史'] and pick['prior'].endswith('结果: '+sign)
        instruction=f"可选用的记录为[{pick['old']}]，当次结果为{sign}。{pick['bridge']}如果使用这段联系，只讲题面及其变化，方法作为建议。"
    new=left+'历史事实只以学情记录为准。'+instruction+'保留清楚的数学解释'+after
    return dict(x,teacher=[x['teacher'][0],dict(x['teacher'][1],content=new)])

def controls():
    g=guides()
    links=R/'targets/matches.jsonl'
    assert sha(links)==read(links.with_suffix('.json'))['picks']
    ms=rows(links)
    src=collect(ms,g)
    base,math,state=[fixture(k) for k in CONDITIONS[:3]]
    facts=rows(R/'targets/stats.jsonl')
    assert sha(R/'targets/stats.jsonl')==read(R/'targets/state.json')['proof']
    out=[]; group=defaultdict(list)
    for i,z in enumerate(ms):group[z['q']].append(i)
    replace={j:a[(k+1)%len(a)] for a in group.values() for k,j in enumerate(a)}
    assert sorted(replace)==sorted(replace.values())==list(range(128))
    for i,(z,x,b,m,s) in enumerate(zip(ms,state,base,math,facts,strict=True)):
        r=choose(z,src,g)
        assert z['id']==x['id']==s['id']==m['id']==b['id'] and z['q']==qid(x)
        j=replace[i]
        assert ms[j]['q']==z['q'] and ((j!=i)==(len(group[z['q']])>1))
        assert extend(m,s['text'])==x
        c=revised(x,z)
        arms=[b,m,x,extend(m,facts[j]['text']),c,extend(c,LABEL+r['control']),extend(c,LABEL+r['hint'])]
        assert all(all(a[k]==b[k] for k in ('public','content','id','prediction')) for a in arms)
        prompts={k:t['teacher'] for k,t in zip(CONDITIONS,arms,strict=True)}
        lengths={k:len(encode(v)) for k,v in prompts.items()}
        assert lengths['general']==lengths['evolve'] and max(lengths.values())+192<=32768
        assert all('#' not in r[k] and not any(c.isdigit() for c in r[k]) for k in ('hint','control'))
        out.append(dict(i=i+1,id=x['id'],q=qid(x),situation=situation(z),lengths=lengths,prompts=prompts,
                        swap=j+1,different=prompts['shuffled']!=prompts['state'],**r))
    assert sum(t['swap']!=t['i'] for t in out)==101
    return out,src

def main():
    ls,src=controls()
    E.mkdir(exist_ok=True)
    for name,vs in [('conditions',ls),('sources',src)]:
        f=E/(name+'.jsonl')
        if not f.exists():lines(f,vs)
        assert rows(f)==vs
    proof=dict(items=len(ls),arms=list(CONDITIONS),reasons=dict(Counter(x['reason'] for x in ls)),
        donors=len(src),clusters=len({s['cluster'] for s in src}),swaps=sum(x['swap']!=x['i'] for x in ls),
        swap_changed=sum(x['different'] for x in ls),source=sha(E/'sources.jsonl'),
        choices=sha(E/'conditions.jsonl'),risks=sha(SRC/'risks.tsv'),program=sha(SRC/'adapt.py'),
        plan=sha(R/'教师干预约定.md'),matches=sha(R/'targets/matches.jsonl'))
    path=E/'setup.json'
    if not path.exists():dump(path,proof)
    assert read(path)==proof
    print(proof)
if __name__=='__main__':main()
