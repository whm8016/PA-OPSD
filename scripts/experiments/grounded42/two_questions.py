"""Prepare teacher-only probes of a time-safe counterfactual and two ways to begin one lesson."""
from collections import Counter
from decimal import Decimal,ROUND_HALF_UP
from itertools import groupby
from pathlib import Path
import re
import shutil
import sys
import traceback

from . import R,SRC,TEACHER,fixture,header,qid,read,rows,dump,lines,sha
from ..education21 import records as rec
from ..tutor_harness20.design import ids,encode,tokenizer
from .adapt import E
from .state import facts,show
from .targets import guides,extend

PLAN=R/'同题两种问法约定.md'
PAIRS=SRC/'first_questions.tsv'
PINNED={PLAN:'185e02b5d4ee4bddecc4e51d6056b820b0ec1720f6de584e456f051699d9a8b9',
        PAIRS:'eebfee9c9281a7af23c7b94106282a730cafe65e71b3073c6e4f5c7639dcf959',
        R/'historycheck01/verified.json':'0699c42a70941639f962db027ea644524c3672cc0ea25b52dd9b4da8e77d564b',
        E/'locked.json':'b3e957d20493356874c73d9bf2221c3101a76a9007546f8216270caecf2aae0c'}
ARMS={'relation':('clean','relation','math','state','strict'),
      'depth':('clean','own','peer','explicit','explicit_peer')}
FREE='只根据这个比例调节第一问的提示详略。'
DIRECT='比例较低时把问题拆成具体的一小步，较高时让学生自己找关系或列式。'


def questions():
    items={}
    for line in PAIRS.read_text('utf8').splitlines():
        k,step,openq=line.split('\t')
        assert k.isdigit() and k not in items and step!=openq
        for text in (step,openq):
            assert text.endswith('？') and text.count('？')==1
            assert not re.search(r'上次|以前|之前|你会了|你当时|你用过|你刚才|你忘记|上回|<\||[【】\[\]]',text)
            t=ids(text)
            assert len(t)<192 and tokenizer().decode(t)==text
        items[k]=(step,openq)
    assert len(items)==57 and items['4145']==items['2198'] and items['4143']==items['2197']
    return items


def cutoff_summary(p,target):
    own=p['cur']
    assert (own['q'],own['cluster'])==(target['q'],target['cluster'])
    boundary=min(own['t'],target['t'])
    entries=[x for x in p['h'] if x['t']<boundary]
    keep=[x for b in rec.first(entries) for x in b if x['cluster']!=target['cluster']]
    dates=sorted({x['t'] for x in keep})
    assert len(dates)>=3 and dates[-1]<boundary
    assert all(v['t']<own['t'] and v['t']<target['t'] for v in keep)
    windows=[facts([v for v in keep if v['t']==date]) for date in dates[-3:]]
    leaf=facts([v for v in keep if set(v['leaves']).intersection(target['leaves'])])
    math=facts([v for v in keep if target['math'] and v['math'] and
           all(v['math'][w]==target['math'][w] for w in ('op','condition','goal_key'))])
    total=facts(keep)
    text='学生记录（只供备课，答对次数/总次数）\n每类相似题面只取最早一批，排除本题同类题面。全部'+show(total)
    text+='，最近三个作答时刻从早到晚依次为'+'、'.join(map(show,windows))+'。'
    text+=('同一细知识点'+show(leaf)+'。' if leaf[1] else '未见相同细知识点的记录。')
    if math[1]:
        text+='有标注且关系、条件和所求同类的题为'+show(math)+'。'
    text+='只据此调节提示详略。证据少或表现不一时把问题拆小。别复述数字，也别推断用过的步骤或错因。'
    return dict(boundary=boundary,dates=dates[-3:],positions=[x['j'] for x in keep],eligible=total,
                recent=windows,leaf=leaf,same_math=math,text=text)


def percentage(stat):
    y,n=stat['eligible']
    assert 0<=y<=n
    return (Decimal((y+4)*100)/Decimal(n+5)).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP)


def single_number(original,counterfactual,own,other):
    assert original[:-1]==counterfactual[:-1]
    a,b=original[-1]['content'],counterfactual[-1]['content']
    left='平滑后的累计正确率为'+str(own)+'%'
    right='平滑后的累计正确率为'+str(other)+'%'
    assert a.count(left)==1 and b.count(right)==1 and a.replace(left,right)==b
    first,second=encode(original),encode(counterfactual)
    assert len(first)==len(second) and (first==second)==(own==other)
    # Ensure token differences are confined to the numbers displayed.
    changed=[i for i,(j,k) in enumerate(zip(first,second,strict=True)) if j!=k]
    for j in changed:
        assert tokenizer().decode([first[j]]).isdigit() and tokenizer().decode([second[j]]).isdigit()
    return changed


def comparison_prompt(public,relation,value=None,direction=False):
    note='本题可用的数学关系\n'+relation+'\n这次直接向学生提第一个数学问题，不回顾旧题，不说历史统计，不给答案。'
    if value is not None:
        note+='\n只统计严格在先的不同题面。平滑后的累计正确率为'+str(value)+'%。'
        note+=DIRECT if direction else FREE
    return extend({'teacher':public},note)['teacher']


def package_data():
    for p,h in PINNED.items():
        assert sha(p)==h,p
    frozen=read(E/'locked.json')
    assert sha(E/'probe.jsonl')==frozen['probe'] and sha(E/'boundaries.jsonl')==frozen['boundaries']
    assert sha(SRC/'probe_gpu.py')==frozen['trainer']
    assert sha(R/'targets/stats.jsonl')==read(R/'targets/state.json')['proof']
    assert sha(E/'conditions.jsonl')==read(E/'setup.json')['choices']
    assert sha(R/'historycheck01/timeline.jsonl')==read(R/'historycheck01/verified.json')['hashes']['timeline.jsonl']
    people=rec.inputs()
    controls=rows(E/'conditions.jsonl')
    previous=rows(E/'probe.jsonl')
    moments=rows(R/'historycheck01/timeline.jsonl')
    stats=rows(R/'targets/stats.jsonl')
    fit=fixture('clean')
    examples=questions()
    g=guides()
    assert set(examples)==set(g)
    allcases={k:[] for k in ARMS}
    audit=[]
    for i,(p,c,x,t,w,base) in enumerate(zip(people,controls,previous,moments,stats,fit,strict=True),1):
        j=c['swap']
        donor=people[j-1]
        now=p['cur']
        q=now['q']
        assert 1<=j<=128 and j==t['other'] and i==x['i']==c['i']==t['student']
        assert p['sample_id']==c['id']==x['id']==w['id']==base['id']
        assert q==qid(base)==c['q']==donor['cur']['q']==stats[j-1]['q']
        orig=cutoff_summary(p,now)
        assert all(w[k]==orig[k] for k in ('eligible','leaf','same_math','text','dates','recent','positions'))
        revised=cutoff_summary(donor,now)
        prior=stats[j-1]
        assert set(revised['positions'])<=set(prior['positions'])
        omitted=set(prior['positions'])-set(revised['positions'])
        assert len(omitted)==t['tied']+t['after']
        assert all(v['t']>=now['t'] for v in donor['h'] if v['j'] in omitted)
        assert (prior['text']!=revised['text'])==bool(omitted)
        assert x['prompts']==c['prompts'] and x['prompts']['clean']==base['teacher']
        # Keep the original rollout and reviewed continuation, including their preassigned focus locations.
        prompts=x['prompts']
        hint=g[q][1]
        relation=extend(base,'本题数学核对（只供备课）\n'+hint)['teacher']
        assert prompts['math'][-1]['content']==relation[-1]['content']+'可先这样问：'+g[q][2]
        strict=extend(dict(teacher=prompts['math']),revised['text'])['teacher']
        assert (strict==prompts['shuffled'])==t['strict']
        assert (strict==prompts['state'])==(i==j)
        inputs=dict(clean=prompts['clean'],relation=relation,math=prompts['math'],state=prompts['state'],strict=strict)
        allcases['relation'].append(dict(x,prompts=inputs))
        # The second contrast uses only the public input, the mathematical relation and at most one aggregate.
        a,b=percentage(orig),percentage(revised)
        options=dict(clean=comparison_prompt(base['public'],hint))
        shifted={}
        for first,second,rule in [('own','peer',False),('explicit','explicit_peer',True)]:
            options[first]=comparison_prompt(base['public'],hint,a,rule)
            options[second]=comparison_prompt(base['public'],hint,b,rule)
            shifted[first]=single_number(options[first],options[second],a,b)
        assert shifted['own']==shifted['explicit']
        step,openq=examples[q]
        for msg in options.values():
            assert step not in str(msg) and openq not in str(msg)
        tokens=[ids(s) for s in (step,openq)]
        k=next(k for k,(w1,w2) in enumerate(zip(*tokens)) if w1!=w2)
        allcases['depth'].append(dict(i=i,id=x['id'],prompts=options,sample=tokens[0],target=tokens[1],
                                      focus=dict(sample=k,target=k)))
        sizes={}
        for name,rs in allcases.items():
            r=rs[-1]
            assert tuple(r['prompts'])==ARMS[name]
            sizes[name]=[len(encode(ps)) for ps in r['prompts'].values()]
            assert max(sizes[name])+max(len(r['sample']),len(r['target']))<32768
        audit.append(dict(student=i,other=j,q=q,image='image_' in header(base),strict_before=not omitted,
                     original_cutoff=now['t'],donor_cutoff=donor['cur']['t'],dropped=sorted(omitted),
                     own=orig,other_state=revised,own_pct=str(a),other_pct=str(b),difference=shifted['own'],
                     step=step,open_question=openq,relation=hint,lengths=sizes))
    assert len(audit)==128 and sum(len(u['dropped']) for u in audit)==240
    assert sum(bool(u['dropped']) for u in audit)==33 and sum(u['student']!=u['other'] for u in audit)==101
    return allcases,audit


def write_readable(cases):
    out=['# 57 道题的两种数学开场','',
         '同题使用相同两句。左侧先给一个中间步骤，右侧让学生自己找关系。两者都是待核查的候选，未得到学生学习效果验证。含图题只依据文字和已有数学关系来提问，不据此推断学生从图上读到了什么。','',
         '|题号|训练人数|先拆一步|自己选方法|','|---|---:|---|---|']
    for q,g in groupby(sorted(cases,key=lambda r:int(r['q'])),lambda r:r['q']):
        items=list(g)
        first=items[0]
        assert all(r['step']==first['step'] and r['open_question']==first['open_question'] for r in items)
        image='（图）' if first['image'] else ''
        out.append(f"|[{q}](../pair05/逐人对照.html#fit-{first['student']}){image}|{len(items)}|{first['step']}|{first['open_question']}|")
    return '\n'.join(out)+'\n'


def main(tag):
    assert __debug__ and re.fullmatch('contrastprep[0-9]{2}',tag)
    d=R/tag
    d.mkdir()
    shutil.copyfile(Path(__file__),d/'program.py')
    try:
        arms,cases=package_data()
        for name,content in arms.items():
            target=d/name
            target.mkdir()
            lines(target/'probe.jsonl',content)
            dump(target/'locked.json',dict(conditions=list(ARMS[name]),n=len(content),parent=TEACHER,
                probe=sha(target/'probe.jsonl'),plan=sha(PLAN),trainer=sha(SRC/'probe_gpu.py'),
                program=sha(d/'program.py'),source=sha(E/'locked.json'),prompts=sha(PAIRS)))
        lines(d/'inputs.jsonl',cases)
        (d/'两种开场.md').write_text(write_readable(cases),'utf8')
        counts=dict(people=len(cases),items=len({x['q'] for x in cases}),image=sum(x['image'] for x in cases),
                    timing_fixes=sum(bool(x['dropped']) for x in cases),excluded=sum(len(x['dropped']) for x in cases),
                    rewired=sum(x['student']!=x['other'] for x in cases),numbers=dict(Counter(len(x['difference']) for x in cases)),
                    non_ties=sum(x['own_pct']!=x['other_pct'] for x in cases))
        report=dict(counts=counts,
            input_sha={str(p):sha(p) for p in [*PINNED,E/'conditions.jsonl',E/'probe.jsonl',R/'targets/stats.jsonl',
                       SRC/'relations.tsv',R/'historycheck01/timeline.jsonl']},
            files={p.relative_to(d).as_posix():sha(p) for p in d.rglob('*') if p.is_file()},
            preparation_only=True,gpu=0,updates=0,dev=0,api=0)
        dump(d/'verified.json',report)
        print(counts)
    except Exception:
        (d/'error.txt').write_text(traceback.format_exc(),'utf8')
        raise


if __name__=='__main__':
    main(*sys.argv[1:])
