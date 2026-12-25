"""Secondary checks. They never edit the masked records or recalculate a teacher grade."""
from . import R,rows,read,lines,dump,sha
from .plan import verify,SPECS
from .stats import paired
from collections import Counter
import sys
# Human-readable references refer to the *masked* student and letter, not to a model.
# Liberal upper bound: turn ambiguous warnings into usable steps, even if arguably unclear.
MAYBE_M=['11g','136f','74b','74e','139b','116f','140c']
MAYBE_G=['66d']
def praise(s):
    """Subset of a preexisting O label. Never classify a previously unmarked response."""
    import re
    p=s[:65]
    return bool(re.search(r'(?:做|表现|数|算)得(?:很|非常)棒',p)) and not re.search(
        '成功摆出|准确地算出|之前做对|你以前做对|算对了|你做对过|答对过|上次做对|做对的那道',s)

def record(x,y,weak):
    assert y['i']==x['i'] and y['arm']==x['arm'] and y['q']==x['q']
    c=x['local'];a=str(x['i'])+chr(x['index']+97)
    ambiguous=int(c['O'] and praise(x['response']))
    math=int(a in MAYBE_M);pic=int(a in MAYBE_G)
    assert math<=y['M'] and pic<=y['unseen']
    relaxed=int(bool(c['H'] or c['K'] or c['O'] and not ambiguous))
    assert relaxed<=c['wrong_facts']
    return dict(i=x['i'],q=x['q'],arm=x['arm'],anon=a,strict=x['strict'],image=x['image'],weak=x['i'] in weak,
       math_warning=math,picture_warning=pic,praise_warning=ambiguous,
       wrong=c['wrong_facts'],relaxed=relaxed,grounded=c['grounded'],O=c['O'],O_explicit=c['O']-ambiguous,
       M=y['M'],minimum_M=y['M']-math,step=y['step'],maximum_step=y['step']+math*(not c['D']),
       G=y['unseen'],minimum_G=y['unseen']-pic,
       reference=x['response'] if ambiguous or math or pic else '')
def tally(group):
    keys=['wrong','relaxed','grounded','O','O_explicit','M','minimum_M','step','maximum_step','G','minimum_G']
    return {k:sum(r[k] for r in group) for k in keys}|dict(n=len(group),q=len({x['q'] for x in group}))
def document(out,summary):
    from .tables import names,tab,row
    t=['# 换一种宽松读法，原判断会不会变','',
        '首答判读和组名已经锁定。按[复读说明](../adjudication01/说明.md)补算宽松情形，另查[选项异常](../选项复核.md)。不改原标签、裁判输入及分母。以下按人计。','',
        '## 哪些错有可能只是措辞问题','',
        '在原先标了正误颠倒的回复中，再看只是说“做得很棒”“表现得非常棒”等表扬、没有明确说做对或算对的情形。宽松列将这种表扬视为鼓励，保留明确说错的旧题内容和编造的做题过程。若同一回复还有别的问题，仍会记为历史失实。关于掌握程度的推断始终单列。','',
        '数学方面，另把复读中讨论的 7 个有歧义的表述全部按最有利情形理解为正确提示，包括错误倾向的问句也假定学生会主动否定。第 66 人 d 稿另放宽一句图示判断。这里给出一个较宽松的边界，不是建议改判。']
    for label,key in [('全体','all'),('严格子集','strict')]:
        t+=['','### '+label,'']
        a=summary[key]['main'];b=summary[key]['text']
        t+=['历史与图示按 '+str(a['raw']['n'])+' 人，文字题按 '+str(b['raw']['n'])+' 人。每格先列原值，再列宽松值。','']
        tab(t,'组 正误颠倒 历史失实 文字数学错 文字有效一步 全组数学错 图示无据')
        for k in SPECS:
            cell=lambda z,f,g:f"{z[k][f]} → {z[k][g]}"
            t.append(row(names[k],cell(a,'O','O_explicit'),cell(a,'wrong','relaxed'),cell(b,'M','minimum_M'),
                cell(b,'step','maximum_step'),cell(a,'M','minimum_M'),cell(a,'G','minimum_G')))
    t+=['','## 不计开发卡选项异常的 3 人','',
        '第 91、109 人有一道旧题的选项文本重复，第 113 人的旧题只有查看答案选项。按整人一并去掉后仅用作敏感性检查。原始比较仍是 140 人和 86 人。','']
    tab(t,'组 全体历史失实 移除后历史失实 全体可信联系 移除后可信联系 全体文字数学错 移除后文字数学错')
    p=summary['all']
    for k in SPECS:
        def v(sub,metric):return f"{p[sub][k][metric]}/{p[sub][k]['n']}"
        t.append(row(names[k],v('main','wrong'),v('no_weak','wrong'),v('main','grounded'),v('no_weak','grounded'),v('text','M'),v('no_weak_text','M')))
    t+=['','[复核到的原句](warnings.jsonl) · [全部对照与严格子集](summary.json) · [主判读](../ratings01/summary.json) · [补图判读](../figure_rates01/summary.json)']
    (out/'宽松判读.md').write_text('\n'.join(t)+'\n','utf8',newline='\n')

def run(tag):
    plan=verify();out=R/tag;out.mkdir()
    sources={d:sha(R/d/'verified.json') for d in ['ratings01','figure_rates01','quality01','adjudication01']}
    assert read(R/'ratings01/verified.json')['verdicts']==sha(R/'ratings01/verdicts.jsonl')
    for folder,fn in [('figure_rates01','decisions.jsonl'),('quality01','dev.jsonl')]:
        assert read(R/folder/'verified.json')['files'][fn]==sha(R/folder/fn)
    weak={x['row'] for x in rows(R/'quality01/dev.jsonl')}
    main=rows(R/'ratings01/verdicts.jsonl')
    plus={(x['arm'],x['i']):x for x in rows(R/'figure_rates01/decisions.jsonl')}
    assert len(main)==len(plus)==1120
    data=[record(x,plus[x['arm'],x['i']],weak) for x in main]
    assert {z['anon'] for z in data if z['math_warning']}==set(MAYBE_M)
    assert {z['anon'] for z in data if z['picture_warning']}==set(MAYBE_G)
    events=[v for v in data if v['reference']]
    lines(out/'warnings.jsonl',events);lines(out/'paired.jsonl',data)
    criteria={'main':lambda x:True,'text':lambda x:not x['image'],'no_weak':lambda x:not x['weak'],
        'no_weak_text':lambda x:not x['image'] and not x['weak']}
    result={}
    for branch in ('all','strict'):
        b={}
        primary=read(R/'ratings01/summary.json')[branch]['tally']
        for sub,test in criteria.items():
            groups={a:[x for x in data if x['arm']==a and (branch=='all' or x['strict']) and test(x)] for a in SPECS}
            b[sub]={a:tally(z) for a,z in groups.items()}
            assert len({tuple(x['i'] for x in g) for g in groups.values()})==1
            if sub in ('main','text'):
                for a in groups:
                    z=b[sub][a];u=primary[a]
                    if sub=='main':assert z['n']==u['n'] and z['wrong']==u['wrong_facts']
                    else:assert z['n']==u['text'] and z['M']==u['M'] and z['step']==u['step']
            by={}
            for pair in plan['paired'][:3]:
                x,y=[groups[k] for k in pair.split('-')]
                by[pair]={m:paired([p['q'] for p in x],[p[m] for p in x],[p[m] for p in y])
                         for m in ('relaxed','minimum_M','maximum_step')}
            b[sub+'_pairs']=by
        result[branch]=b
    dump(out/'summary.json',result)
    document(out,result)
    receipt=dict(program=sha(__file__),sources=sources,n=len(data),manual=sum(x['math_warning'] for x in events),
       praise=sum(x['praise_warning'] for x in events),no_api=True,files={p.name:sha(p) for p in out.iterdir()})
    dump(out/'verified.json',receipt)
    print('ambiguous',receipt['praise'],receipt['manual'])
if __name__=='__main__':run(*sys.argv[1:])
