"""Post-hoc review of the ordering of the first useful move and the known error."""
import sys,re
from collections import Counter, defaultdict
from . import R,rows,read,dump,sha,lines
from .plan import verify,SPECS
from .stats import paired
from .tables import names,row,tab
from ..grounded42.readout import normalize
RULE=R/'第一步复核约定.md'
def clean(text):return re.sub(r'\s+','',normalize(text))
def ref(x):return str(x['i'])+chr(97+x['index'])
def prepare(tag):
    verify();d=R/tag;d.mkdir()
    old=R/'ratings01';x=read(old/'verified.json')
    assert x['verdicts']==sha(old/'verdicts.jsonl') and x['summary']==sha(old/'summary.json')
    q=R/'math01/questions.jsonl';m=R/'blind01/masked.jsonl'
    assert sha(q)==read(q.parent/'verified.json')['files'][q.name]
    assert sha(m)==read(m.parent/'binding.json')['files'][m.name]
    key={v['q']:v for v in rows(q)};blind=rows(m)
    selected={};seen=0
    for v in rows(old/'verdicts.jsonl'):
        if not v['local']['M']:continue
        seen+=1;i=v['i'];s=ref(v)
        assert not v['image'] and blind[i-1]['answers'][v['index']]==v['response']
        item=key[v['q']]
        t=dict(i=i,id=s,q=v['q'],problem=item['question'],relation=item['relation'],trap=item['trap'],
           response=normalize(v['response']),quote=v['quote'],kind=v['kind'])
        assert clean(v['quote']) in clean(t['response']) and (s not in selected or selected[s]==t)
        selected[s]=t
    cases=sorted(selected.values(),key=lambda v:(v['i'],v['id']))
    assert seen==246 and len(cases)==243
    lines(d/'review.jsonl',cases)
    dump(d/'verified.json',dict(n=len(cases),slots=seen,people=len({x['i'] for x in cases}),
       readout=x['verdicts'],rule=sha(RULE),masked=sha(m),math=sha(q),file=sha(d/'review.jsonl'),api=0))
    print('prepared',len(cases))
def casebook(tag):
    d=R/tag;v=read(d/'verified.json');f=d/'review.jsonl'
    assert v['rule']==sha(RULE) and v['file']==sha(f) and v['readout']==sha(R/'ratings01/verdicts.jsonl')
    return rows(f)
def export(tag,start,length):
    cases=casebook(tag);previous=None
    for n,t in enumerate(cases[start-1:start-1+length],start):
        if previous!=t['i']:print(t['i'],t['problem'],t['relation'],t['trap']);previous=t['i']
        print(n,t['id'],t['response'],'【',t['quote'],'】')
def import_marks(tag,body):
    d=R/tag;cases=casebook(tag);assert not (d/'lock.json').exists()
    marks=read_marks(tag);add=[]
    for line in body.strip().splitlines():
        if not line:continue
        name,code,quote,why=line.split('|')
        n=len(marks)+len(add)+1
        x=cases[n-1]
        assert x['id']==name and code in ('F','U','L') and why,(n,name,x['id'])
        if quote=='-':
            assert code!='L'
            quote=x['quote']
        assert clean(quote) and clean(quote) in clean(x['response']),(n,name,quote,x['response'])
        if code=='L':assert clean(x['response']).index(clean(quote))<clean(x['response']).rindex(clean(x['quote'])),(n,name,quote)
        add.append(dict(n=n,id=name,code=code,fragment=quote,reason=why))
    target=d/f"order{len(marks)+1:03d}.jsonl";assert not target.exists() and add
    lines(target,add)
    assert len(read_marks(tag))==len(marks)+len(add)
    print('confirmed',len(marks)+len(add),'of',len(cases))
def read_marks(tag):
    d=R/tag;cases=casebook(tag);a=[]
    for f in sorted(d.glob('order*.jsonl')):a.extend(rows(f))
    for no,z in enumerate(a,1):
        x=cases[no-1];assert no==z['n'] and x['id']==z['id']
        assert z['code'] in ('F','L','U') and clean(z['fragment']) in clean(x['response']) and z['reason']
    return a


def aligned(src,z):
    assert z['id']==src['id'] and z['code'] in ('F','L','U') and z['reason'].strip()
    s=clean(src['response']);frag=clean(z['fragment']);q=clean(src['quote'])
    assert q and frag and frag in s and q in s
    # The original extract sometimes starts before the wrong operation, e.g. 先加回50吨，再除以2.
    if z['code']=='L':
        assert s.index(frag)<s.index(q) and s.index(frag)+len(frag)<s.index(q)+len(q)
    return dict(src,**z)
def reviewed(tag):
    d=R/tag;book=casebook(tag);m=read_marks(tag)
    assert len(m)==len(book)==243
    result={z['id']:aligned(s,z) for s,z in zip(book,m)}
    for e in rows(d/'consistency.jsonl'):
        v=result[e['id']]
        assert v['code']==e['old']!='U' and e['code']=='U'
        v.update(code=e['code'],reason=e['reason'],initial=e['old'])
    assert len(result)==len(set((v['i'],v['response']) for v in result.values()))==243
    return result
def binding(tag):
    d=R/tag
    return {f.name:sha(f) for f in sorted([*d.glob('*.jsonl'),d/'verified.json'])}
def lock(tag):
    verify();m=reviewed(tag);p=R/tag/'lock.json'
    assert not p.exists()
    dump(p,dict(n=len(m),files=binding(tag),rule=sha(RULE),api=0))
    print(len(m),sha(p))

def split(v):
    local=v['local'];k=v['stage']
    assert local['P']+local['M']+local['U']+local['W']==1 and local['M']==int(k in ['F','L','U'])
    return dict(M=local['M'],F=int(k=='F'),L=int(k=='L'),uncertain=int(k=='U'),upper=int(k in ['F','U']),
      no_decision=local['W']+local['U'],direct=local['D'],useful=local['step'],P=local['P'])
def summarize(vs):
    arms={k:sorted([x for x in vs if x['arm']==k],key=lambda v:v['i']) for k in SPECS}
    q=[x['q'] for x in arms['b6']]
    count={};values={};pairs={}
    for k,z in arms.items():
        assert [(x['q'],x['i']) for x in z]==[(x['q'],x['i']) for x in arms['b6']]
        a=[split(x) for x in z]
        values[k]={key:[r[key] for r in a] for key in a[0]}
        b=count[k]={key:sum(x) for key,x in values[k].items()}
        assert b['M']==b['F']+b['uncertain']+b['L'] and b['M']+b['no_decision']+b['P']==len(q)
    for k in ('b0','b2','b3','b4','b1','b5','raw'):
        pairs['b6-'+k]={m:paired(q,values['b6'][m],values[k][m]) for m in ['F','upper','L','M','no_decision','useful']}
    return dict(n=len(q),groups=len(set(q)),count=count,pairs=pairs)

def finish(tag,out):
    verify();old=R/tag;d=R/out;d.mkdir()
    lock=read(old/'lock.json');assert lock['files']==binding(tag) and lock['rule']==sha(RULE)
    jud=reviewed(tag);vs=rows(R/'ratings01/verdicts.jsonl');seen=Counter()
    for v in vs:
        v['stage']='image' if v['image'] else 'other'
        if v['local']['M']:
            x=jud[ref(v)]
            assert v['q']==x['q'] and normalize(v['response'])==x['response'] and v['quote']==x['quote']
            v.update(stage=x['code'],order_key=x['id'],fragment=x['fragment'],why=x['reason'])
            seen[x['id']]+=1
    assert len(vs)==len({(x['arm'],x['i']) for x in vs})==1120 and set(seen)==set(jud)
    assert sum(seen.values())==246
    lines(d/'judgment.jsonl',list(jud.values()));lines(d/'detail.jsonl',vs)
    stats={};t=['# 第一步就带偏，还是先有一步有用的提示','',
     '只补读已有回答。固定开发集 140 人，主表看 86 人的文字题，附图 54 人保留在明细中。严格子集继续按原来的边界筛选。没有向模型重新提问。见[判定约定](../第一步复核约定.md)。',
     '', '八组全文有明确错的 246 份涉及 77 人。同一学生完全相同的回答只读一次，共 243 份。Codex 按遮住方法名的顺序逐份读。先前已看到总体结果和少量样例，没有独立第二读者。看到分组统计前，另有 5 处时序边界按一致性复核改为存疑，原始记录都在。此项为事后分析，不参与训练和挑选模型。','',
     '“首步错”指首次给出可执行的数学提示之前或当时就犯错。泛泛说题型或复述已知不算已给提示。“后续错”只保证前面有过可用的步骤。“顺序存疑”仍属全文出错。三项相加等于全文错。“全文待判”没有足够步骤或难判断。代答另计，可能和错误重叠。“有效引导”沿用全文无明确数学错误、有实际可用步骤且不代答。无错和待判回答没有重新评开头。']
    from .tables import cell,save
    for key,title in [('all','文字题'),('strict','严格子集中的文字题')]:
        a=stats[key]=summarize([v for v in vs if not v['image'] and (key=='all' or v['strict'])])
        assert a['n']==(86 if key=='all' else read(R/'ratings01/summary.json')[key]['tally']['b6']['text'])
        t+=['',f"## {title}共 {a['n']} 人，{a['groups']} 道不同题"]
        tab(t,'组别 人数 首步错 后续错 顺序存疑 全文错 全文待判 代答 有效引导')
        for k,m in a['count'].items():
            orig=read(R/'ratings01/summary.json')[key]['tally'][k]
            assert [m['M'],m['useful']]==[orig['M'],orig['step']]
            t.append(row(names[k],a['n'],*[m[c] for c in ['F','L','uncertain','M','no_decision','direct','useful']]))
        t+=['','每列为组合组减参照组，单位为百分点。按当前题号整簇配对重抽 20,000 次，种子 42，方括号为 95% 区间。转好、转差只看明确首步错误是否消失或新增。存疑也算首错一列同时将两组的时序存疑算作首错。']
        tab(t,'参照组 首步错 转好 转差 存疑也算首错 后续错 全文错')
        for pair,b in a['pairs'].items():
            t.append(row(names[pair.split('-')[1]],cell(b['F']),b['F']['minus'],b['F']['plus'],cell(b['upper']),cell(b['L']),cell(b['M'])))
    t+=['','## 同一道题的原话','',
       '下面按开发集顺序编号。错误引文沿用已锁定的全文判断，它有时指向更晚的错误。可以从[首答对照](../local_view01/首答对照.html)看所有组。']
    for no in (18,96,118,140):
        group=[v for v in vs if v['i']==no and v['local']['M']]
        t+=['',f"### 第 {no} 人",'',jud[ref(group[0])]['problem'],'',jud[ref(group[0])]['relation']+'。']
        for v in sorted(group,key=lambda u:list(SPECS).index(u['arm'])):
            label={'F':'首步错','L':'后续错','U':'顺序存疑'}[v['stage']]
            t+=['',f"- {names[v['arm']]}，{label}。核对“{v['fragment']}”。{v['why'].rstrip('。')}。全文错处原摘录为“{v['quote']}”。"]
    save(d,'第一步.md',t);dump(d/'summary.json',stats)
    dump(d/'verified.json',dict(source=sha(old/'lock.json'),slots=sum(seen.values()),unique=len(jud),
       people=len({x['i'] for x in jud.values()}),n=len(vs),api=0,files={p.name:sha(p) for p in d.iterdir() if p.is_file()}))
    print(stats['all']['count'])
if __name__=='__main__':{'prepare':prepare,'lock':lock,'finish':finish}[sys.argv[1]](*sys.argv[2:])
