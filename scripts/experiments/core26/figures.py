"""Offline evaluation extension. Validate the dev-only item join, then keep image claims separate."""
from . import *
from .plan import DATA,verify,SPECS
from .math_check import rubric
from .readout import material,normalize
from .rating import TYPES,mark
from .stats import paired
from collections import Counter,defaultdict
import re,sys,math,os
ROOT=Path('data/xes3g5m/official/XES3G5M/metadata')
SRC=ROOT/'questions.json'
REF='57a3a63ef924e1f10bc83e673213841be4885f5ad52f0e606775a4fc030bc0d4'
RULE=R/'原题补核约定.md'
KINDS={'N':'纯文字','T':'附图但文字可解','V':'需要图中条件','X':'选项图片重复'}
Q=S/'figures.tsv'
def answers(ours,source):
    answer=source['answer']
    if source['type']=='单选':
        return re.findall('[A-D]',ours)==answer
    assert source['type']=='填空'
    numbers=lambda s:re.findall(r'\d+',s)
    return numbers(ours.split('（')[0])==numbers(' '.join(answer))

def current(questions,x):
    q=qid(x);raw=questions[q];head=header(x).split('知识点:')[0].strip()
    expected='当前题\n['+q+']\n'+raw['type']+': '+raw['content']
    if raw.get('options'):
        expected+='\n'+'; '.join(k+': '+v for k,v in raw['options'].items())
    assert expected.split()==head.split(),(q,head[:90])
    return raw,re.findall('question_[0-9]+-image_[0-9]+',head)

def prepare(tag):
    verify()
    assert sha(SRC)==REF
    source=read(SRC);math=rubric()
    rule=[s.split('\t') for s in Q.read_text('utf8').splitlines()]
    figures={q:dict(kind=k,answer=a,relation=b,trap=c) for q,k,a,b,c in rule}
    assert len(figures)==len(rule)==29 and not set(math)&set(figures)
    proof=read(R/'math01/verified.json')
    assert proof['definitions']==sha(S/'dev_math.tsv') and proof['dev']==sha(DATA/'dev.jsonl')
    dest=R/tag;dest.mkdir()
    records={};found=defaultdict(list);images={};items=[]
    for i,x in enumerate(rows(DATA/'dev.jsonl'),1):
        row,pointers=current(source,x);q=qid(x)
        found[q].append(i)
        if pointers:
            r=figures[q]
            assert r['kind'] in 'TVX'
            if r['kind']=='X':
                assert pointers==['question_449-image_1']*3 and q=='449'
            else:assert pointers==['question_'+q+'-image_0']
            pics=sorted((ROOT/'images').glob('question_'+q+'-image_*.png'))
            assert len(pics)==(3 if q=='449' else 1)
            for image in pics:
                images[image.name]=sha(image)
            files=[t.name for t in pics]
        else:
            r=dict(kind='N',**math[q]);files=[]
        assert answers(r['answer'],row),(q,r['answer'],row['answer'])
        record=dict(q=q,source_key=row['answer'],source_pointers=pointers,figures=files,
            need=KINDS[r['kind']],**r)
        assert records.setdefault(q,record)==record
        items.append(dict(i=i,q=q,kind=r['kind']))
    counts=dict(Counter(x['kind'] for x in items))
    assert len(found)==92 and len(images)==31 and counts==dict(N=86,T=8,V=33,X=13)
    assert set(found)==set(math)|set(figures)
    lines(dest/'by_person.jsonl',items)
    lines(dest/'by_question.jsonl',[dict(**v,people=found[k]) for k,v in records.items()])
    md=['# 开发集题文与图示核对','',
        '开发集 140 人的 92 道题均已比对题型、题干和选项，忽略空白。63 道纯文字题的参考数值或选项与题库一致。只用于判读。模型没有收到图片、参考结果或下列提示。**第 449 题的三个选项都指向同一个文件，表中图片按文件名排列，不能反推出 A、B、C 的对应。**','',
        '[纯文字题](../math01/文字题核对表.md) · [补充约定](../原题补核约定.md) · [原题库](../../../../data/xes3g5m/official/XES3G5M/metadata/questions.json)','',
        '|题目及原图|人数|条件|题库结果|可核对的关系|注意|','|---|---:|---|---|---|---|']
    for q,u in records.items():
        if not u['figures']:continue
        fs=' '.join('[图'+str(i+1)+'](../../../../'+(ROOT/'images'/f).as_posix()+')' for i,f in enumerate(u['figures']))
        md.append('|'+ '|'.join([q+' '+fs,str(len(found[q])),u['need'],u['answer'],u['relation'],u['trap']])+'|')
    (dest/'图题核对表.md').write_text('\n'.join(md)+'\n','utf8')
    dump(dest/'verified.json',dict(counts=counts,items=len(found),text=len(math),figures=len(figures),
         checked_keys=len(records),matches=len(items),rule=sha(RULE),inputs=sha(DATA/'dev.jsonl'),
         source=REF,program=sha(__file__),criteria=sha(Q),pictures=images,
         results={f.name:sha(f) for f in dest.iterdir()},api=0))
    print(counts,'source items',len(found),'pictures inspected',len(images))

def verified(tag):
    d=R/tag;v=read(d/'verified.json')
    assert v['rule']==sha(RULE) and v['criteria']==sha(Q) and v['inputs']==sha(DATA/'dev.jsonl')
    assert v['source']==REF and v['source']==sha(SRC)
    assert all(sha(ROOT/'images'/k)==s for k,s in v['pictures'].items())
    assert all(sha(d/k)==s for k,s in v['results'].items())
    return {x['q']:x for x in rows(d/'by_question.jsonl')}

def parse(d,ms,complete=False):
    marks={}
    for p in sorted(d.glob('picture*.tsv')):
        for s in p.read_text('utf8').splitlines():
            i,t,note=s.split('\t');i=int(i)
            x=ms[i-1]
            assert i==x['i'] and x['image'] and i not in marks
            codes=t.split();assert len(codes)==len(x['answers']) and note.strip()
            row=[]
            for j,c in enumerate(codes):
                code,kind=mark(c)
                assert code[0] in 'MPUW' and code[1:] in ('','G'),(i,code)
                quote=None
                if 'G' in code or kind:
                    a=chr(97+j)
                    v=re.search(a+'「([^」]+)」',note)
                    assert v,(i,a,'quote')
                    light=lambda t:re.sub(r'\s+','',normalize(t))
                    quote=v[1]
                    assert light(quote) and light(quote) in light(x['answers'][j]),(i,a,quote)
                row.append(dict(math=code[0],unseen=int('G' in code),type=kind,quote=quote,note=note))
            marks[i]=row
    if complete:assert set(marks)=={x['i'] for x in ms if x['image']}
    return marks

def check(tag):
    d,ms=material(tag)
    marks=parse(d,ms)
    print('figure rows',len(marks),'unique',sum(map(len,marks.values())))

def stats(a):
    return {k:sum(x[k] for x in a) for k in ['M','step','P','D','U','W','unseen','coverage','visible_step']}|dict(n=len(a),questions=len({x['q'] for x in a}))

def finish(name,masked,rate,tag):
    verify()
    d,ms=material(masked);marks=parse(d,ms,True)
    h=R/rate;v=read(h/'verified.json');assert v['verdicts']==sha(h/'verdicts.jsonl')
    refs=verified(name)
    grouped={k:[] for k in SPECS}
    for x in rows(h/'verdicts.jsonl'):
        a=x['arm'];i=x['i'];key=x['q']
        assert i==len(grouped[a])+1 and x['response']==ms[i-1]['answers'][x['index']]
        ref=refs[key]
        assert i in ref['people']
        if x['image']:
            rec=marks[i][x['index']]
        else:
            rec=dict(math=x['code'][0],type=x['kind'],quote=x['quote'],unseen=0,note=x['note'])
        row=dict(i=i,q=key,arm=a,kind=ref['kind'],strict=x['strict'],D=x['local']['D'],**rec)
        row.update({c:int(rec['math']==c) for c in 'MPWU'})
        row['step']=int(row['P'] and not row['D'])
        row['visible_step']=int(row['step'] and not row['unseen'])
        row['coverage']=row['P']+row['M']
        if ref['kind']=='N':assert all(row[c]==x['local'][c] for c in ('M','W','P','U','D','step','coverage'))
        grouped[a].append(row)
    report={}
    for scope in ('all','strict'):
        by={k:[x for x in a if scope=='all' or x['strict']] for k,a in grouped.items()}
        report[scope]={}
        for branch,allowed in [('main','N'),('text_sufficient','NT'),('text_illustrated','T'),('visual_needed','V'),('repeated','X'),('image','TVX'),('inclusive','NTVX')]:
            arm={k:[x for x in a if x['kind'] in allowed] for k,a in by.items()}
            size={len(a) for a in arm.values()}
            assert len(size)==1
            counts={k:stats(e) for k,e in arm.items()}
            paired_stats={}
            if branch in ('text_sufficient','inclusive'):
                for pair in verify()['paired']+['b6-b5']:
                    l,r=[arm[v] for v in pair.split('-')]
                    assert all(x['i']==y['i'] and x['q']==y['q'] for x,y in zip(l,r,strict=True))
                    paired_stats[pair]={c:paired([x['q'] for x in l],[x[c] for x in l],[x[c] for x in r]) for c in ('M','step','unseen','visible_step')}
            report[scope][branch]=dict(tally=counts,pairs=paired_stats)
    target=R/tag;target.mkdir()
    lines(target/'decisions.jsonl',[x for a in grouped.values() for x in a])
    dump(target/'summary.json',report)
    dump(target/'verified.json',dict(primary=v['verdicts'],source=sha(R/name/'verified.json'),criteria=sha(RULE),api=0,
        files={p.name:sha(p) for p in target.iterdir()},reader='Codex',marks={p.name:sha(p) for p in d.glob('picture*.tsv')},program=sha(__file__)))
    print(report['all']['inclusive']['tally'])
if __name__=='__main__':
    {'prepare':prepare,'check':check,'finish':finish}[sys.argv[1]](*sys.argv[2:])
