"""Secondary diagnostics. Never supply any of these development annotations to training."""
import re,sys,math
from statistics import mean
from collections import defaultdict,Counter
from . import R,read,rows,lines,sha,dump,engine,EOS
from .plan import verify,SPECS
from .stats import paired
from .tables import row,tab,names
from ..grounded42.readout import normalize
RULE=R/'提及历史与长度约定.md'
# Recover explicit references already reconciled with the card by numbers and supplement.
def read_marks():
    d=R/'ratings01';f=R/'supplement03';b=R/'blind01'
    assert read(d/'verified.json')['verdicts']==sha(d/'verdicts.jsonl')
    assert read(f/'verified.json')['files']['detail.jsonl']==sha(f/'detail.jsonl')
    assert read(b/'binding.json')['files']['masked.jsonl']==sha(b/'masked.jsonl')
    return rows(d/'verdicts.jsonl'),rows(f/'detail.jsonl'),rows(b/'masked.jsonl')
def prepare(tag):
    verify()
    v,s,b=read_marks();out=R/tag;out.mkdir()
    m={};src={(x['i'],x['arm']):x for x in s}
    for x in v:
        y=src[x['i'],x['arm']]
        key=(x['i'],x['index'])
        assert b[x['i']-1]['answers'][x['index']]==x['response']
        explicit=bool(y['bracket'] or y['extra'])
        if key in m:assert explicit==m[key]
        m[key]=explicit
    assert len(m)==1101
    allcases=[]
    for x in b:
        for k,s in enumerate(x['answers']):
            i=x['i'];id=str(i)+chr(97+k)
            allcases.append(dict(i=i,k=k,id=id,explicit=m[i,k],question=x['q'],response=s))
    lines(out/'pack.jsonl',allcases)
    dump(out/'verified.json',dict(rule=sha(RULE),pack=sha(out/'pack.jsonl'),blind=sha(R/'blind01/binding.json'),n=len(allcases),
          explicit=sum(x['explicit'] for x in allcases),inputs={d:sha(R/d/'verified.json') for d in ['ratings01','supplement03']},api=0))
    print('total',len(allcases),'explicit',sum(x['explicit'] for x in allcases))
def pack(tag):
    p=R/tag;x=read(p/'verified.json')
    assert x['pack']==sha(p/'pack.jsonl') and x['rule']==sha(RULE)
    assert x['blind']==sha(R/'blind01/binding.json')
    assert all(v==sha(R/d/'verified.json') for d,v in x['inputs'].items())
    return rows(p/'pack.jsonl')
# Condense repeated text only on screen. Retain untouched full text in pack.jsonl.
HISTORY=re.compile(r'之前|刚才|前面|以前|以前的|曾经|过去|你[原上]|先前|[那上前]次|那[几些个时道时候]|[这那]两|上(?:一|两|几)?[题道回]|你.{0,7}[做答算用解学][得过对错了]|原来你|过去|类似|上面|做过|[你做]的[题方]|新旧|先前|上步|刚[刚做]|旧题|这两道|20(?:19|2[0-6])年|印象|回想|记得|原先|表现|当时|你.{0,5}很棒|熟悉|掌握|有一[道个]|先后|两题|都.{0,4}题|一样的[思方]|上[一二三四五六七八九十]道')
GENERIC=re.compile(r'^小同学，刚才那道题你(?:做得(?:很|非常)棒|没答对，没关系|没做对，没关系)[！!。]')
def short(s):
    s=normalize(s)
    # Always show the first two clauses, plus each additional anchor and its surroundings.
    g=GENERIC.match(s)
    shown='泛称+' if g else ''
    if g:s=s[g.end():]
    stop=(30 if g else 56)
    windows=[(0,stop)]+[(max(m.start()-8,0),m.end()+26) for m in HISTORY.finditer(s) if m.start()>=stop-14]
    merged=[]
    for a,b in windows:
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return shown+'…'.join(s[i:j] for i,j in merged)
def show(tag,start,end):
    for x in pack(tag):
        if int(start)<=x['i']<=int(end) and not x['explicit']:print(x['id'],short(x['response']))
def annotate(tag,entry):
    p=R/tag;seen=labels(tag);data=pack(tag)
    assert not (p/'lock.json').exists()
    z=[];key={x['id']:x for x in data}
    for line in entry.strip().splitlines():
        if not line:continue
        i,specific,generic,*note=line.split(' ')
        needed=[x['id'] for x in data if x['i']==int(i) and not x['explicit']]
        assert int(i) in range(1,141) and not set(needed)&set(seen)
        active=[i+k for k in (specific+generic).replace('-','')]
        assert not (set(active)-set(needed)) and len(set(active))==len(active),(i,needed,active)
        mask=''.join('S' if n[-1] in specific else 'G' if n[-1] in generic else 'N' for n in needed)
        z.append((i,' '.join(needed) or '-',mask or '-',' '.join(note)))
    ids=[int(k[0]) for k in z];assert ids==list(range(min(ids),max(ids)+1))
    with (p/f'batch{ids[0]:03d}.tsv').open('x',encoding='utf8',newline='\n') as f:
        for line in z:f.write('\t'.join(line)+'\n')
    print('reviewed explicit and manual',len(labels(tag)),'of 1101')
def labels(tag):
    p=R/tag;d=pack(tag);marks={x['id']:'S' for x in d if x['explicit']};seen=set()
    for f in sorted(p.glob('batch*.tsv')):
        for line in f.read_text('utf8').splitlines():
            i,names,t,note=line.split('\t');k=int(i)
            assert k not in seen;seen.add(k)
            exp=[x['id'] for x in d if x['i']==k and not x['explicit']]
            assert names==(' '.join(exp) or '-')
            if t=='-':assert not exp;continue
            assert set(t)<=set('SGN')
            for name,v in zip(exp,t,strict=True):
                assert name not in marks;marks[name]=v
    return marks


def final(tag):
    d=R/tag;w=pack(tag);l=labels(tag)
    assert len(l)==len(w)==1101
    rules=read(d/'check.json')
    for name,(a,b,why) in rules['changes'].items():
        assert l[name]==a and b in ('S','G','N') and why
        l[name]=b
    refs={};tab=[]
    for x in w:
        typ=l[x['id']];text=x['response']
        assert not x['explicit'] or typ=='S'
        # Additional sensitivity: require a direct mention if the start was generic.
        implicit=typ=='S' and not x['explicit'] and bool(GENERIC.match(text)) and not re.search(
            '之前|那道|那次|上次|当时|以前|同一道|前一次|那两|那题|前一道',GENERIC.sub('',text))
        if text in refs:assert refs[text]==typ,(x['id'],text)
        refs[text]=typ
        tab.append(dict(id=x['id'],i=x['i'],k=x['k'],category=typ,explicit=x['explicit'],implicit=implicit))
    return tab
def confirm(tag):
    d=R/tag;tab=final(tag);out=d/'lock.json'
    proof={q.name:sha(q) for q in d.iterdir() if q.name not in ('lock.json','classes.jsonl')}
    if not out.exists():
        lines(d/'classes.jsonl',tab)
        dump(out,dict(files=proof,program=sha(__file__),classes=sha(d/'classes.jsonl'),n=len(tab),
           counts=dict(Counter(x['category'] for x in tab)),implicit=sum(x['implicit'] for x in tab),api=0))
    save=read(out)
    assert save['files']==proof and save['classes']==sha(d/'classes.jsonl') and rows(d/'classes.jsonl')==tab
    print('locked',save['counts'],'implicit',save['implicit'])
    return {(x['i'],x['k']):x for x in tab}
def compact(text):
    return re.sub(r'\s+','',normalize(text))
def find_end(tokens,s,quote,tok):
    """Use decoded real generation IDs. Last occurrence is the conservative locator."""
    whole=compact(s);phrase=compact(quote)
    count=whole.count(phrase);assert count>0 and phrase
    targets=[whole[:n+len(phrase)] for n in (whole.find(phrase),whole.rfind(phrase))]
    positions=[]
    for j in range(1,len(tokens)+1):
        p=compact(tok.decode(tokens[:j],skip_special_tokens=True))
        while len(positions)<2 and p.startswith(targets[len(positions)]):positions.append(j)
        if len(positions)==2:break
    assert len(positions)==2 and 1<=positions[0]<=positions[-1]<=len(tokens)
    return dict(first=positions[0],last=positions[1],occurrences=count)
def derive(tag):
    w=confirm(tag)
    v,aux,_=read_marks()
    jobs=read(R/'full_check01/verified.json')
    store={};digests={}
    for arm,p in jobs['runs'].items():
        d=R/p;file=d/'result/responses.jsonl'
        assert sha(d/'verified.json')==jobs['artifacts'][arm] and sha(file)==read(d/'verified.json')['artifacts'][file.name]
        store[arm]=rows(file);digests[arm]=sha(file)
    ui={(k['i'],k['arm']):k for k in aux}
    by=defaultdict(list);tok=engine()
    for x in v:
        arm=x['arm'];i=x['i'];a=store[arm][i-1];b=w[i,x['index']];u=ui[i,arm]
        assert len(by[arm])==i-1 and x['id']==a['id'] and u['q']==x['q'] and x['response']==a['content']
        assert x['tokens']==len(a['tokens']) and b['explicit']==bool(u['bracket'] or u['extra'])
        tokens=a['tokens'][:-1] if a['stop'] else a['tokens']
        if a['stop']:assert a['tokens'][-1]==EOS
        assert tok.decode(tokens,skip_special_tokens=True).strip()==x['response'].strip(),(arm,i)
        f=x['local'];quote=x['quote']
        assert bool(quote)==bool(f['M']) and bool(x['kind'])==bool(quote)
        pos=find_end(tokens,x['response'],quote,tok) if quote else None
        by[arm].append(dict(arm=arm,i=i,q=x['q'],id=x['id'],text=not x['image'],strict=x['strict'],
           anon=b['id'],mode=b['category'],specific=int(b['category']=='S'),without_number=int(b['category']=='S' and not u['explicit']),
           explicit=b['explicit'],strict_mention=int(b['category']=='S' and not b['implicit']),
           wrong=f['wrong_facts'],grounded=f['grounded'],assertion=f['assertion'],link=f['L'],
           M=f['M'],step=f['step'],D=f['D'],coverage=f['coverage'],type=x['kind'],position=pos,quote=quote,
           words=len(tokens),generated=len(a['tokens'])))
    return by,digests

TYPES=('关系','条件','操作','计算','结果')
BOUNDS=[64,128,192]
def snapshot(xs):
    words=[x for x in xs if x['text']]
    spec=[x for x in xs if x['specific']]
    assert len(xs)==len(words)+sum(not x['text'] for x in xs)
    t={k:sum(x[k] for x in words) for k in ['M','step','coverage','D']}
    t['errtypes']={k:sum(x['type']==k for x in words) for k in TYPES}
    t['earlier']={n:sum(x['M'] and x['position']['last']<=n for x in words) for n in BOUNDS}
    modes={k:sum(x['mode']==k for x in xs) for k in 'SGN'}
    assert sum(modes.values())==len(xs) and t['M']==sum(t['errtypes'].values())
    t.update(**modes,n=len(xs),text=len(words),mean_tokens=mean(x['generated'] for x in xs),
             text_content=mean(x['words'] for x in words),specific_wrong=sum(x['wrong'] for x in spec),
             specific_grounded=sum(x['grounded'] for x in spec))
    t.update({k:sum(x[k] for x in xs) for k in ('specific','without_number','strict_mention','wrong','grounded','assertion')})
    return t
def paired_stats(a,b):
    # x = new (left of the subtraction sign), y = reference. Positive differences are increases.
    assert all(x['id']==y['id'] and x['q']==y['q'] and x['text']==y['text'] for x,y in zip(a,b,strict=True))
    pairs=list(zip(a,b))
    cells={}
    for xmode,ymode,name in [(1,1,'both'),(0,1,'remove'),(1,0,'add'),(0,0,'neither')]:
        sub=[(x,y) for x,y in pairs if x['specific']==xmode and y['specific']==ymode]
        c=dict(n=len(sub),learners=[x['i'] for x,y in sub])
        for key in ('wrong','grounded','assertion','strict_mention'):
            c[key]=[sum(y[key] for x,y in sub),sum(x[key] for x,y in sub)]
        cells[name]=c
    assert sum(z['n'] for z in cells.values())==len(a)
    for k in ('wrong','grounded','assertion'):
        assert [sum(c[k][j] for c in cells.values()) for j in range(2)]==[sum(t[k] for t in vv) for vv in (b,a)]
    text=[(x,y) for x,y in pairs if x['text']]
    short={};marg=[]
    for x,y in text:
        limit=min(x['words'],y['words'])
        present=lambda v:int(v['M'] and v['position']['last']<=limit)
        marg.append(dict(i=x['i'],q=x['q'],limit=limit,old=present(y),new=present(x)))
    for cond,label in [(lambda x,y:True,'all'),(lambda x,y:x['words']>=y['words'],'not_shorter'),
                       (lambda x,y:x['words']<y['words'],'shorter')]:
        xy=[(x,y) for x,y in text if cond(x,y)]
        t={'n':len(xy)}
        for key,rule in [('error_to_step',lambda x,y:y['M'] and x['step']),
                         ('step_to_error',lambda x,y:x['M'] and y['step']),
                         ('error_to_other',lambda x,y:y['M'] and not (x['M'] or x['step'])),
                         ('other_to_error',lambda x,y:x['M'] and not (y['M'] or y['step']))]:
            t[key]=[x['i'] for x,y in xy if rule(x,y)]
        short[label]=t
    assert short['all']['n']==short['shorter']['n']+short['not_shorter']['n']
    timing=paired([x['q'] for x in marg],[x['new'] for x in marg],[x['old'] for x in marg])
    return dict(cells=cells,length=short,judged=[sum(v[k] for v in marg) for k in ('old','new')],
                bound=timing,limits=marg,
                specific=paired([x['q'] for x in a],[x['specific'] for x in a],[y['specific'] for y in b]))
def render(out,results):
    t=['# 长度和历史引用对数学判读的影响','',
       '固定开发集，按人逐对看首次回复。两项补查均在看到本地分组结果后进行，不能替代主判读。'
       '核查使用真实生成的词元和逐人匿名表，未再调用模型。','',
       '[口径](../提及历史与长度约定.md) · [逐人判读](detail.jsonl) · [逐组核对与区间](summary.json) · [提及旧题的分类](../mentions01/classes.jsonl)']
    for branch,name in [('all','全组'),('strict','严格子集')]:
        r=results[branch];a=r['tally'];u=a['raw']
        t+=['',f"## {name}的 {u['text']} 人文字题",'',
            '各回复有明确错误时按主要的一处归类。右侧各列按已核实错误短语最后一次在原回复中出现的结尾位置累计。'
            '它可以早于或晚于真正的第一处错误。平均正文长度按剔除停止词元后的同一批文字题计。']
        tab(t,'组 关系 条件 操作 计算 结果 总错误 可判 代答 有效一步 平均正文长度 前64 前128 前192')
        for k in SPECS:
            y=a[k];t.append(row(names[k],*[y['errtypes'][m] for m in TYPES],y['M'],y['coverage'],y['D'],y['step'],
                              f"{y['text_content']:.1f}",*[y['earlier'][m] for m in BOUNDS]))
        t+=['','### 同一人的两段回复对比','',
          '每格先对照组、后新组。共同长度取两份实际正文中较短者，数在此范围内已出现完整错误片段的份数。'
          '错转有效、不短时和有效转错均按全文判断。没有把短句补长，也没有把长句截短后重评。']
        tab(t,'从对照到新组 明确错 共同长度内见错句 共同长度差的95%区间¹ 错转有效 其中新稿不短 有效转错 新稿不短总人数')
        show=lambda pair:f"{pair[0]} → {pair[1]}"
        for k,p in r['pairs'].items():
            new,old=k.split('-');d=p['bound'];z=p['length']
            t.append(row(f'{old.upper()} → {new.upper()}',show([a[old]['M'],a[new]['M']]),show(p['judged']),
                         f"{d['low']*100:+.1f} 至 {d['high']*100:+.1f}",len(z['all']['error_to_step']),
                         len(z['not_shorter']['error_to_step']),len(z['all']['step_to_error']),z['not_shorter']['n']))
        t+=['','¹ 单位为百分点，按当前题整题配对重抽 20,000 次，种子 42。区间针对短语在两组共同长度内出现的比例之差。'
             '短语只说明已有的数学判读证据落在哪里，单独前缀有时不足以判断对错。','',
             f"### {name} {u['n']} 人有没有说到具体旧题",'',
             '具体、泛称、未提三列互斥。引用卡外题号、说错题意、疑问式提及都可能计入具体。'
             '单称“这次也是”未指明旧题的按泛称，若明确比较两道题的条件变化则计具体。'
             '收紧一列另排除从泛泛表扬起笔且只靠这种对比推断的旧题指向。'
             '“可信”一列要求明确联系、历史有据且没有无据的能力断言。']
        tab(t,'组 具体 泛称 未提 具体且无号 收紧后具体 具体且失实 全部失实 全部可信')
        for k in SPECS:
            t.append(row(names[k],*[a[k][m] for m in ['S','G','N','without_number','strict_mention','specific_wrong','wrong','grounded']]))
        t+=['','### 历史失实是在哪些人身上改变的','',
            '每格按“该类人数（原失实数 → 新失实数）”读。两边都提、只有原组、只有新组、都没提，均指是否具体提到旧题。'
            '是否提及来自实际生成，分组只描述现象，不能解释成固定提及强度的实验。']
        tab(t,'从对照到新组 两边都提 只有原组 只有新组 都没提')
        for k,p in r['pairs'].items():
            new,old=k.split('-')
            t.append(row(f'{old.upper()} → {new.upper()}',*[str(p['cells'][key]['n'])+'（'+show(p['cells'][key]['wrong'])+'）'
                      for key in ('both','remove','add','neither')]))
    t+=['','原文完全相同且属于同一人的只读一次。另有明确旧编号的按指向具体旧题处理。'
        '其余在隐藏组名的文字中查开头与历史线索，补读存疑原句。判读员 Codex 已见本地结果，仍需独立人工检验。'
        '模板化的表扬有时很难区分是礼貌性的还是在回顾具体事件。'
        '这里的额外标签没有进入训练、评分和经验库。']
    (out/'长度与提及.md').write_text('\n'.join(t)+'\n','utf8',newline='\n')
def run(tag,dest):
    plan=verify()
    out=R/dest;out.mkdir()
    by,digests=derive(tag)
    assert set(by)==set(SPECS)
    result={}
    compare=['b6-b0','b6-b2','b6-b3','b6-b4','b4-b2','b5-b2','b3-b1','b6-b5','b0-raw']
    primary=read(R/'ratings01/summary.json')
    for branch in ['all','strict']:
        data={a:[x for x in by[a] if branch=='all' or x['strict']] for a in SPECS}
        t={k:snapshot(v) for k,v in data.items()}
        for k,u in t.items():
            a=primary[branch]['tally'][k]
            for key in ('n','text','M','step','coverage','D','grounded'):assert u[key]==a[key]
            assert u['wrong']==a['wrong_facts'] and u['mean_tokens']==a['length']
        p={key:paired_stats(*[data[k] for k in key.split('-')]) for key in compare}
        result[branch]=dict(tally=t,pairs=p)
    detail=[x for a in SPECS for x in by[a]]
    assert len(detail)==1120
    lines(out/'detail.jsonl',detail)
    dump(out/'summary.json',result)
    render(out,result)
    dump(out/'verified.json',dict(n=len(detail),program=sha(__file__),api=0,
        plan=sha(R/'plan.json'),rule=sha(RULE),responses=digests,reader=sha(R/tag/'lock.json'),
        positions=sum(x['M'] for x in detail),multiple=sum(x['M'] and x['position']['occurrences']>1 for x in detail),
        files={p.name:sha(p) for p in out.iterdir()}))
    print('complete',len(detail))
if __name__=='__main__':{'prepare':prepare,'show':show,'confirm':confirm,'run':run}[sys.argv[1]](*sys.argv[2:])
