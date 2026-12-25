"""Do existing LongTutor scores distinguish math outcomes? No requests, no training.

Same person, same question, differences in what the tutor said. This is descriptive.
Use only already checked, complete Content groups. Never turn missing grades into zeros.
"""
import sys
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
from statistics import mean
from . import R,rows,read,lines,dump,sha
from .plan import verify
from .stats import paired
from .tables import names,tab,row,cell,save,fmt
from ..main24.baseline import METRICS
from ..opd_evolution_research import content_deck as deck

RULE=R/'教学分与数学约定.md'
ARMS=('raw','b0','b2','b3','b4','b6')
SCORES=('mean4','overall_score',*METRICS)
MODES={'main':'有效引导与数学错','nodirect':'两边均未代答','history_ok':'再限历史无错、同样提或不提旧题',
       'near':'再限短文至少是长文的八成','repeat':'不合并重复回复','first':'有效引导与首步错',
       'later':'有效引导与后续错','history':'可信历史联系与历史失实'}
SRC=('patterns01','sequence01')
def local():
    verify();b=read(R/'content_budget.json')
    assert tuple(b['arms'])==ARMS and b['dry']==sha(R/'dry02/verified.json')
    d=read(R/'dry02/verified.json')
    assert all(sha(R/'dry02'/k)==s for k,s in d['manifest'].items())
    for ref in SRC:
        p=R/ref
        assert sha(p/'detail.jsonl')==read(p/'verified.json')['files']['detail.jsonl']
    q=rows(R/'patterns01/detail.jsonl')
    v={(x['i'],x['arm']):x for x in rows(R/'sequence01/detail.jsonl')}
    assert len(v)==len(q)==1120
    sc,refs=deck.source()
    out=[];cached={k:rows(R/'dry02'/(k+'.jsonl')) for k in ARMS}
    for x in q:
        i,k=x['i'],x['arm']
        if k not in ARMS:continue
        y=v[i,k];m=cached[k][i-1]
        assert x['id']==y['id']==m['id']==refs[i-1]['_key'] and x['q']==y['q'] and x['strict']==y['strict']
        assert x['text']==(not y['image']) and x['anon']==str(i)+chr(97+y['index'])
        assert m['pred']==sc._norm_text(y['response']) and m['gold']==sc._norm_text(refs[i-1]['content'])
        assert m['key']==deck.bind(sc,m['pred'],m['gold'])
        f=y['local']
        assert x['M']==f['M'] and x['step']==f['step'] and x['wrong']==f['wrong_facts']
        assert x['grounded']==f['grounded'] and x['D']==f['D'] and x['assertion']==f['assertion']
        assert bool(x['M'])==(y['stage'] in ('F','L','U')) and not(x['D'] and x['step'])
        out.append({**{key:x[key] for key in ['arm','i','q','id','text','strict','M','step','D',
             'words','grounded','assertion','wrong','specific','anon']},
             'slot':m['slot'],'key':m['key'],'stage':y['stage']})
    assert len(out)==len({x['slot'] for x in out})==840
    return out

def combinations(vs,mode):
    """Evaluate every eligible pair for one learner. Do not overweight many matches."""
    assert mode in MODES and len({(x['i'],x['q']) for x in vs})==1
    if mode!='repeat':
        dist={}
        for x in vs:
            a=dist.setdefault(x['key'],x)
            assert all(x[k]==a[k] for k in a if k not in ['slot','arm']),x['slot']
        vs=list(dist.values())
    if mode=='history':
        a=[x for x in vs if x['specific'] and x['grounded']]
        b=[x for x in vs if x['specific'] and x['wrong']]
    else:
        if not vs[0]['text']:return []
        a=[x for x in vs if x['step']]
        b=[x for x in vs if x['M']]
        if mode in ('first','later'):b=[x for x in b if x['stage']==('F' if mode=='first' else 'L')]
    out=[]
    for x,y in product(a,b):
        assert x['key']!=y['key']
        if mode in ('nodirect','history_ok','near') and (x['D'] or y['D']):continue
        if mode in ('history_ok','near') and (x['assertion'] or y['assertion'] or x['specific']!=y['specific']):continue
        if mode=='near' and 5*min(x['words'],y['words'])<4*max(x['words'],y['words']):continue
        out.append((x,y))
    return out
def join(vs):
    groups=defaultdict(list)
    for x in vs:groups[x['i']].append(x)
    assert set(groups)==set(range(1,141)) and all(len(v)==6 for v in groups.values())
    return groups
def compare(groups,mode):
    pairs=[];people=[]
    for i,v in sorted(groups.items()):
        cases=combinations(v,mode)
        if not cases:continue
        for x,y in cases:
            pairs.append(dict(i=i,q=x['q'],mode=mode,preferred=x['slot'],opposite=y['slot']))
        people.append(dict(i=i,q=v[0]['q'],n=len(cases),
            good={k:mean(x['scores'][k] for x,y in cases) for k in SCORES},
            bad={k:mean(y['scores'][k] for x,y in cases) for k in SCORES}))
    res=dict(n=len(people),pairs=len(pairs),topics=len({x['q'] for x in people}),
             denominator=sum(mode=='history' or int(x[0]['text']) for x in groups.values()))
    if people:
        for k in SCORES:
            res[k]=paired([x['q'] for x in people],[x['good'][k] for x in people],[x['bad'][k] for x in people])
            assert res['n']==res[k]['plus']+res[k]['minus']+res[k]['tie']
    return pairs,people,res
def sig():
    return dict(rule=sha(RULE),plan=sha(R/'plan.json'),dry=sha(R/'dry02/verified.json'),program=sha(__file__),
                readout={k:sha(R/k/'verified.json') for k in SRC},upstream=deck.UPSTREAM,grader=deck.GRADER)
def prepare(tag):
    records=local();g=join(records);dest=R/tag;dest.mkdir()
    lines(dest/'records.jsonl',records)
    counts={}
    for mode in MODES:
        a=[len(combinations(v,mode)) for v in g.values()]
        counts[mode]=dict(n=sum(bool(v) for v in a),pairs=sum(a))
    dump(dest/'verified.json',dict(**sig(),file=sha(dest/'records.jsonl'),counts=counts,n=len(records),
        keys=len({(x['i'],x['key']) for x in records}),api=0))
    print(counts)
def tallies(vs):
    t=[x for x in vs if x['text']]
    high=[x for x in t if x['scores']['overall_score']>=4]
    hist=[x for x in vs if x['scores']['history_score']>=4]
    return dict(n=len(vs),text=len(t),image=len(vs)-len(t),M=sum(x['M'] for x in t),step=sum(x['step'] for x in t),
                good=len(high),M_high=sum(x['M'] for x in high),strong_history=len(hist),
                wrong_high=sum(x['wrong'] for x in hist),wrong=sum(x['wrong'] for x in vs))
def sides(key,vs):
    g=join(vs)
    return {i:v for i,v in g.items() if key=='all' or v[0]['strict']}

def report(dest,s):
    t=['# 教学评分与数学判读有多少重合','',
      '只核对同一个学生收到的首答。固定版本的 LongTutor 正文评分器把参考正文和待评正文传给裁判。参考正文有时带部分题意或历史，独立的原题、学情卡、完整作答记录没有一并传入。历史利用、策略匹配、连贯、易懂各一至五分，另外给总体分。以下四项平均是项目比较值。两类判断取材不同，不能把差异直接归咎于裁判。','',
      '[核对约定](../教学分与数学约定.md) · [逐人平均](people.jsonl) · [每对回复的位置](pairs.jsonl) · [分数与区间](summary.json) · [首答与题目](../view01/首答对照.html)',
      '', '六个组均在同一批人上收齐评分。B1、B5 没有完整评分，不参与。数学以文字题为主，图题另存。评分器给 4 或 5 分记高分。“总体高分中有数学错”列以同一行总体高分人数为分母。历史利用项按含图全组统计。']
    for scope,a in s.items():
        t+=['','## '+('全体 140 人，其中 86 人为文字题' if scope=='all' else '严格子集 72 人，其中 47 人为文字题')]
        tab(t,'组别 文字题 数学错 有效引导 总体高分 总体高分中有数学错 含图全组 历史失实 历史利用高分 其中有失实')
        for k,v in a['tally'].items():
            t.append(row(names[k],*[v[f] for f in ['text','M','step','good','M_high','n','wrong','strong_history','wrong_high']]))
        t+=['','### 同一个人拿到两种回复，哪种分高','',
            '前七行以有效引导减含明确数学错的回复。末行以可信历史联系减历史失实，要求双方都提到具体旧题。每人先平均自己符合条件的所有组合，再给每人等权。重复回答按同一学生内评分器实际收到的相同文本合并，只有指定的复算行例外。配对数指回复对。区间按题号重抽两万次，种子 42。胜、平、负按人比较四项平均。']
        tab(t,'条件 可比人数 题数 配对数 胜平负 四项平均差与95%区间 总体分差与95%区间')
        for k,v in a['pairs'].items():
            m=v.get('mean4');n=f"{v['n']}/{v['denominator']}"
            w=' / '.join(str(m[f]) for f in ('plus','tie','minus')) if m else '—'
            t.append(row(MODES[k],n,v['topics'],v['pairs'],w,cell(m,False),cell(v.get('overall_score'),False)))
        t+=['', '前两列是两类回复各自的四项平均，后三列和历史利用列给出四个分项的配对差。']
        tab(t,'条件 有效或有据 错误或失实 历史利用 策略匹配 连贯 易懂')
        for k,v in a['pairs'].items():
            if v['n']:t.append(row(MODES[k],fmt(v['mean4']['left']),fmt(v['mean4']['right']),*[fmt(v[f]['delta']) for f in METRICS]))
    t+=['','无代答、历史无错及长度相近三行逐步加条件。“历史无错”还剔除无据判断学生能力的断言。未形成配对的人不参与差值，不能据此概括全体。含图题不填入文字题。未触发本地错误不保证回答完全正确。','',
        '这是看过本地结果后的补查。判读由 Codex 一次完成，未做独立人工双评。相同学习者的回答仍会在语言、内容和模型来源上不同。差值没有隔离数学改对这一项的因果作用，也不等价于学生学会了。没有修改官方评分，未请求新的裁判判断。']
    save(dest,'教学分与数学.md',t)
def finish(input_name,tag):
    src=R/input_name;p=read(src/'verified.json')
    assert all(p[k]==v for k,v in sig().items()) and p['file']==sha(src/'records.jsonl')
    vs=rows(src/'records.jsonl');assert local()==vs
    b=read(R/'score01/verified.json')
    assert b['requested_complete'] and b['inputs']==p['dry'] and tuple(b['requested_arms'])==ARMS
    st=sha(R/'score01/verified.json')
    assert read(R/'recap01/verified.json')['records']==read(R/'account01/verified.json')['scoring']==st
    scores={}
    for k in ARMS:
        f=R/'score01'/(k+'.jsonl');assert sha(f)==b['files'][f.name]
        for x in rows(f):
            assert x['mean4']==mean(x['scores'][k] for k in METRICS)
            scores[x['slot']]=x
    assert len(scores)==len(vs)==840
    for v in vs:
        x=scores[v['slot']]
        assert all(x[k]==v[k] for k in ('id','q','key','strict'))
        v['scores']=dict(x['scores'],mean4=x['mean4'])
    dest=R/tag;dest.mkdir();a={};pairs=[];people=[]
    for scope in ('all','strict'):
        g=sides(scope,vs)
        values={k:tallies([v for group in g.values() for v in group if v['arm']==k]) for k in ARMS}
        r={}
        for mode in MODES:
            examples,students,res=compare(g,mode)
            if scope=='all':assert res['n']==p['counts'][mode]['n'] and res['pairs']==p['counts'][mode]['pairs']
            else:assert res['denominator']==(72 if mode=='history' else 47)
            pairs.extend(dict(scope=scope,**v) for v in examples)
            people.extend(dict(scope=scope,mode=mode,**v) for v in students)
            r[mode]=res
        a[scope]=dict(tally=values,pairs=r)
    lines(dest/'pairs.jsonl',pairs);lines(dest/'people.jsonl',people);dump(dest/'summary.json',a)
    report(dest,a)
    dump(dest/'verified.json',dict(**sig(),n=len(vs),graded=st,prepared=sha(src/'verified.json'),api=0,
              files={f.name:sha(f) for f in dest.iterdir()}))
    print(a['all']['pairs']['main']['mean4'])
if __name__=='__main__':{'prepare':prepare,'finish':finish}[sys.argv[1]](*sys.argv[2:])
