"""Offline diagnostics. Preserve all locked labels, predictions, and official denominators."""
import re,sys
from collections import Counter
from . import R,read,rows,card,lines,sha,dump
from .plan import verify,DATA,SPECS
from .tables import names,row,tab
from .numbers import DIGITS
from .stats import paired

WRITTEN=re.compile(r'第\s*([0-9]+)\s*题|题(?:目|号)?(?:为|是)?\s*([0-9]{2,5})(?=[中里的是，、。:：\s]|$)|［\s*([0-9]+)\s*］')
def identifiers(text):
    """Specific constructions only. Do not assume that an arbitrary number refers to a problem."""
    return sorted({a or b or c for a,b,c in WRITTEN.findall(DIGITS.sub('',text))})

def intro(text):
    s=text.lstrip()
    same=s.startswith('你做对过')
    first=re.split(r'[，,。？！?!\n]',s,maxsplit=1)[0]
    return same,same and first.rstrip().endswith('吗')

def evidence(events):
    if not events:return 'none'
    if all(events):return 'correct'
    return 'mixed' if any(events) else 'incorrect'

def scope(v):
    """One block per method and cohort. Include empty-history rows."""
    n=len(v)
    assert n
    return {'n':n,**{k:sum(x[k] for x in v) for k in
     ('opening','question','reversed','same_and_reversed','bracket','extra','explicit','wrong',
      'explicit_wrong','silent_wrong','silent_grounded','linked_step','image_unseen','wrong_image_or_math',
      'without_history_claim_error','credible_step','M','usable','visible','grounded')},
      'most_frequent':Counter(x['start'] for x in v).most_common(4)}

def sensitivity(keys,x,y):
    """Per-person paired difference, equal-weight item difference, and leave-one-item-out extrema."""
    assert len(keys)==len(x)==len(y)
    n=len(keys);sizes=Counter(keys);deltas=Counter()
    assert len(sizes)>1
    for k,a,b in zip(keys,x,y,strict=True):deltas[k]+=int(a)-int(b)
    mass=sum(deltas.values())
    drops={k:(mass-deltas[k])/(n-sizes[k]) for k in sizes}
    by_item=sum(deltas[k]/sizes[k] for k in sizes)/len(sizes)
    obj=paired(keys,x,y)
    assert abs(obj['delta']-mass/n)<1e-12
    return dict(**obj,macro_item=by_item,drop_min=min(drops.values()),drop_max=max(drops.values()),
                by_item={k:dict(n=sizes[k],difference=deltas[k],omit=drops[k]) for k in sizes})

def run(tag):
    design=verify()
    base=R/'ratings01';pics=R/'figure_rates01';mark=R/'blind01'
    lock=read(R/'consistency01/verified.json')
    assert not lock['mismatches'] and lock['files']=={p.name:sha(p) for p in mark.glob('*.tsv')}
    assert read(base/'verified.json')['verdicts']==sha(base/'verdicts.jsonl')
    assert read(pics/'verified.json')['files']['decisions.jsonl']==sha(pics/'decisions.jsonl')
    assert read(R/'numbers02/verified.json')['deployment']==sha(R/'numbers02/deployment.jsonl')
    assert all(sha(DATA/f)==z for f,z in read(DATA/'verified.json')['files'].items())
    ids=rows(R/'numbers02/deployment.jsonl')
    all_pics=rows(pics/'decisions.jsonl')
    f={(x['i'],x['arm']):x for x in all_pics}
    numbers={(x['i'],x['arm']):x for x in ids}
    assert len(numbers)==len(f)==len(ids)==len(all_pics)==1120
    ras=rows(base/'verdicts.jsonl'); learners=rows(DATA/'dev.jsonl')
    all_rows=[];by={a:[] for a in SPECS}
    for x in ras:
        i=x['i'];a=x['arm'];m=f[i,a];v=x['local'];person=learners[i-1];s=x['response']
        nr=numbers[i,a]
        assert len(by[a])==i-1 and x['q']==nr['q']==m['q'] and x['id']==person['id']
        assert bool(v['cites'])==bool(nr['old'])
        records=card(person)['可引用历史']
        states=[z.splitlines()[-1].split(': ')[-1] for z in records]
        assert set(states)<={'正确','错误'}
        seen={z.splitlines()[0].strip('[]') for z in records}
        extra=identifiers(s)
        opening,question=intro(s)
        explicit=bool(extra or nr['brackets'])
        z=dict(i=i,arm=a,q=x['q'],strict=x['strict'],text=not x['image'],state=evidence([k=='正确' for k in states]),
            start=s.strip()[:4],opening=opening,question=question,reversed=v['O'],same_and_reversed=opening*v['O'],
            bracket=v['cites'],extra=int(bool(extra)),extra_ids=extra,extra_in_card=[j for j in extra if j in seen],
            explicit=explicit,wrong=v['wrong_facts'],explicit_wrong=explicit*v['wrong_facts'],
            silent_wrong=(not explicit)*v['wrong_facts'],silent_grounded=(not explicit)*v['grounded'],
            linked_step=v['grounded']*m['visible_step'],image_unseen=m['unseen'],wrong_image_or_math=int(bool(m['M'] or m['unseen'])),
            without_history_claim_error=int(not (v['wrong_facts'] or v['B'])),
            credible_step=int(bool(m['visible_step'] and not v['wrong_facts'] and not v['B'])),
            M=m['M'],usable=m['step'],visible=m['visible_step'],grounded=v['grounded'])
        if z['text']:assert z['credible_step']==v['strict_step'] and z['linked_step']==v['cautious_step_link']
        assert z['linked_step']<=z['credible_step']<=z['visible']<=z['usable']
        by[a].append(z);all_rows.append(z)
    train=rows(DATA/'fit.jsonl'); ledger=rows(DATA/'ledger.jsonl')
    origin=[]
    for j,(v,y) in enumerate(zip(train,ledger,strict=True)):
        assert v['id']==y['id'] and j==v['i']==y['i']
        opening,_=intro(y['text']);seen=[z.endswith('正确') for z in card(v)['可引用历史']]
        local=bool(v['corr'])
        if local:assert v['corr']['keep'][0]==0
        origin.append(dict(i=j+1,state=evidence(seen),has_positive=any(seen),local=local,
                     full_open=opening,exposed_open=opening and not local))
    assert len(origin)==128 and sum(x['local'] for x in origin)==29
    study=dict(n=len(origin),local=sum(x['local'] for x in origin),any_correct=sum(x['has_positive'] for x in origin),
               demo=sum(x['full_open'] for x in origin),fallback=sum(x['exposed_open'] for x in origin))
    summaries={}
    for a,group in by.items():
        assert len(group)==140
        cohorts={'all':group,'strict':[v for v in group if v['strict']],'text':[v for v in group if v['text']],
                 'omit128':[v for v in group if v['i']!=128],
                 'no_449':[v for v in group if v['q']!='449']}
        for k in ('none','mixed','correct','incorrect'):cohorts[k]=[v for v in group if v['state']==k]
        summaries[a]={k:scope(sub) for k,sub in cohorts.items()}
        assert summaries[a]['all']['n']==sum(summaries[a][k]['n'] for k in ('none','mixed','correct','incorrect'))
    effects={}
    for p in design['paired']+['b6-b5','b4-b3','b3-b0','b3-raw','b6-raw']:
        g,h=p.split('-')
        effects[p]={}
        for k in ('M','usable','wrong','grounded','visible','credible_step','linked_step'):
            samples={}
            for which,req in [('text',lambda v:v['text']),('full',lambda v:True)]:
                rec=[(u,v) for u,v in zip(by[g],by[h],strict=True) if req(u)]
                assert all(u['i']==v['i'] and u['q']==v['q'] for u,v in rec)
                samples[which]=sensitivity([u['q'] for u,_ in rec],[u[k] for u,_ in rec],[v[k] for _,v in rec])
            effects[p][k]=samples
    dest=R/tag;dest.mkdir()
    lines(dest/'detail.jsonl',all_rows)
    lines(dest/'openings.jsonl',origin)
    dump(dest/'summary.json',dict(groups=summaries,training=study,effects=effects))
    render(dest,summaries,study,effects,all_rows)
    dump(dest/'verified.json',dict(api=0,files={p.name:sha(p) for p in dest.iterdir()},program=sha(__file__),
         sources={k:sha(R/k/'verified.json') for k in ['data02','ratings01','figure_rates01','consistency01','numbers02']}))
    print(study,[(a,summaries[a]['all']['opening']) for a in SPECS])

def render(dest,summary,training,effects,detail):
    t=['# 题号、表扬与数学事实','',
       '本页是查看主结果后进行的排查。没有增加训练、生成、裁判调用或改动已锁定的判读。部署表按固定开发人数计算。每组 140 人，文字题 86 人，严格子集 72 人。','',
       '## “你做对过”在什么情况下出现','',
       f"128 人里有 {training['any_correct']} 人的训练卡至少有一道旧题答对。完整示范有 {training['demo']}/128 以“你做对过”四字开头。首错组有 {training['local']} 份材料沿旧稿前缀学习改正段，首个词元都没有直接监督。其余 99 人中有 {training['fallback']} 人学到这个开头。比较的是实际交给模型的文本，不把这些文字归为原始 DeepSeek 统一风格。",'',
       '去掉开头空白后只查这四个字。再单列首个分句以“吗”收尾的问句。问句不自动当成断言。正误颠倒是先前隐藏组名时对整段回复的判读，不靠正则推测学生经历。']
    z=summary['raw']
    tab(t,'组 四字开头 其中问句 其中整段正误颠倒 全部正误颠倒 '+' '.join(s+str(z[k]['n'])+'人中该开头' for k,s in [('incorrect','全错'),('none','无题'),('mixed','对错都有'),('correct','全对')]))
    for a in SPECS:
        e=summary[a];b=e['all']
        t.append(row(names[a],*[b[k] for k in ('opening','question','same_and_reversed','reversed')],*[e[k]['opening'] for k in ('incorrect','none','mixed','correct')]))
    no,err,both=(summary['b3'][k] for k in ('none','incorrect','mixed'))
    t.extend(['',f"B3 在没有可引用旧题的 {no['n']} 人中有 {no['question']} 人问是否做对过。在仅有错题的 {err['n']} 人中有 {err['same_and_reversed']} 人用这个开头且将正误说反。这组很小，不能外推频率。同时有正答、错答的 {both['n']} 人里，B3 有 {both['reversed']} 份将正误说反。",'',
       '## 报出旧题号和说错旧题是两件事','',
       '主表只计方括号旧题号。这里另外找中文的“第…题”“题目…”“题号为…”及全角方括号。任何编号包含当前题号。下面三列按整条回复统计历史失实，无法说明某处具体编号就是失实之处。最后一列要求讲明可用的旧题关系且整条回复没有失实和无据能力断言。'])
    tab(t,'组 方括号旧题号 另种写法 任何编号 历史失实 有号且失实 无号仍失实 无号有可信联系')
    for a in SPECS:
        b=summary[a]['all']
        t.append(row(names[a],*[b[k] for k in ('bracket','extra','explicit','wrong','explicit_wrong','silent_wrong','silent_grounded')]))
    items=[f"{names[x['arm']]} 第 {x['i']} 人用 {','.join(x['extra_ids'])}" for x in detail if x['extra']]
    found=sum(len(x['extra_in_card']) for x in detail)
    called=sum(len(x['extra_ids']) for x in detail)
    t+=['',('其他写法逐条复核。'+'，'.join(items)+f'。其中 {found}/{called} 能在当时可见的学情卡中找到。' if called else '没有识别出其他写法的题号。')+'[逐条数据](detail.jsonl)','',
        '## 同一份回复同时过几关','',
        '有效一步要求给出可执行的数学提示，全文没有明确数学错且未代答。有图时以源图补核。逐列再排除无依据的图示断言、历史失实与无据能力断言，最后要求说出具体可信的数学联系。没有提起历史的回复也可过前三关。第四关只适合分析个性化，缺少有用历史时不应逼导师类比。']
    for s,label in [('all','全体含图'),('text','主表文字题'),('strict','严格子集含图')]:
        t+=['',f"### {label} {z[s]['n']} 人"]
        tab(t,'组 有效一步 剔除无据图示 再剔除失实及无据能力判断 还说清有用联系')
        for a in SPECS:t.append(row(names[a],*[summary[a][s][k] for k in ('usable','visible','credible_step','linked_step')]))
    t+=['','## 结果是否依赖某一道题','',
        '同题多名学习者可能影响幅度。主读数按人算，另让每道题贡献同样权重。每次去除整道题的所有学习者后，余下按人配对，列出所有结果的最小和最大值。这是敏感性检查，取值范围不是置信区间。正数表示左组更高，单位是百分点。按题号重抽样的 95% 区间见文末链接。']
    tab(t,'对照 口径 数学错按人 按题 去一题范围 有效一步按人 按题 去一题范围')
    for pair,p in effects.items():
        for s in ('text','full'):
            vals=[]
            for k in ('M','usable'):
                v=p[k][s]
                vals.extend([f"{100*v['delta']:+.1f}",f"{100*v['macro_item']:+.1f}",f"{100*v['drop_min']:+.1f} 至 {100*v['drop_max']:+.1f}"])
            t.append(row(pair.upper(),'文字' if s=='text' else '含图',*vals))
    t+=['','## 第 128 人和重复图像指针','',
        ('第一轮检查进度时显示过第 128 人一组旧回复的部分分数，本轮沿用敏感性检查。' if R.name.endswith('_r2') else '本轮核查进度时，曾显示第 128 人一组教学评分的部分信息。')+
        '判读时未打开匿名对应表。第 128 人属于附图题，不影响文字题 86 人。补列不计这 1 人，以及不计重复选项指针的 449 题时的情况。完整结果保留。']
    tab(t,'组 范围 数学错 有效一步 历史失实 可信联系')
    for a,zs in summary.items():
        for k,label in [('all','全体'),('omit128','去第128人'),('no_449','去449题')]:
            w=zs[k];t.append(row(names[a],label+str(w['n'])+'人',*[w[j] for j in ('M','usable','wrong','grounded')]))
    t+=['','[训练开头来源](openings.jsonl) · [逐份读数](detail.jsonl) · [全部统计与题号](summary.json) · [同题完整对照](../ratings01/verdicts.jsonl) · [仅文字结果](../ratings01/summary.json) · [另核图题](../figure_rates01/summary.json)']
    (dest/'补充复核.md').write_text('\n'.join(t)+'\n',encoding='utf8',newline='\n')

if __name__=='__main__':run(*sys.argv[1:])
