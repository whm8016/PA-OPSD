"""Supplemental checks on anchor specificity. Never change the frozen primary contrast."""
from . import *
from .guard import validate, result, events
from .edition import rebuild
from .editor import edits
from .judge import blind, votes
from .arbiter import A2, raw
from collections import Counter
import re,sys

TAG='blind4'
SPEC=SRC/'ref_edits.tsv'
PLAN=R/'旧题指代补查说明.md'
# Keys occur in the question, with markup and the time/knowledge fields excluded.
# For each edited description exactly one question on that learner's card must match.
FIND={
 '3816':('被减数末尾多写了一个0',),'3813':('7看成了1','3看成了5'),
 '4144':('底角为30','顶角'),'3815':('十位上的3错写成了9','个位上的8错写成了6'),
 '1935':('数回','有没有连线'),'159':('菱形','AC=14','BD=8'),
 '686':('薇儿往返的平均速度',),'1929':('菱形','AC=20','BD=11'),
 '4135':('从A点','到B点','最短路线'),'1366':('平行四边形','线段AF是'),
 '780':('从学校经过市中心到养老院',),'450':('单选:','平行四边形','面积','D:40')}
OTHER={'4144':'4143','3815':'3816','159':'3639','1929':'3639','450':'2412'}

def specs():
    rules={}
    for line in SPEC.read_text('utf8').splitlines():
        n,q,cat,a,b,c,d,why=line.split()
        i=int(n)
        assert i not in rules and len(why)>=8 and (c=='-')==(d=='-')==(cat=='编号')
        assert q in FIND
        rules[i]=dict(i=i,old=q,kind=cat,ce=(a,b),te=(c,d),why=why)
    assert len(rules)==15 and set(rules).isdisjoint([37,74])
    assert Counter(x['kind']for x in rules.values())==dict(编号=7,底角=4,对角线=2,数位=1,题型=1)
    return rules

def clean(s):
    a=s.split('知识点:')[0].split('时间:')[0]
    return re.sub(r'\s+','',a.replace('$',''))

def check_anchors(t,z,ce,te,rule):
    hs=events(t)
    matches=[]
    for p in z['ce_proof']:
        q=p['old']
        found=[k for k,val in hs.items()if all(word in clean(val)for word in FIND[q])]
        assert found==[q] and hs[q]==p['record'],(t['i'],q,found)
        matches.append(dict(q=q,keywords=list(FIND[q]),result=result(hs[q]),sha=digest(hs[q])))
    for code in [*hs,t['q']]:
        assert not re.search(r'(?<!\d)'+code+r'(?!\d)',ce),(t['i'],code)
    other=None
    if rule['kind']!='编号':
        q=rule['old']
        q2=OTHER[q]
        assert q2 in hs and q2!=q
        assert rule['ce'][1]==rule['te'][1]and rule['ce'][1] in ce and rule['te'][1] in te
        numeric=re.findall(r'\d+',rule['ce'][1])
        raw=clean(hs[q]).split(']')[1]
        if q=='450':
            assert '四个选项'in rule['ce'][1] and re.findall(r'[A-Z]:',raw)==['A:','B:','C:','D:']
        else:
            conditions={'4144':r'底角为(\d+)','159':r'AC=(\d+)，BD=(\d+)',
                '1929':r'AC=(\d+)，BD=(\d+)','3815':r'十位上的(\d+)错写成了(\d+)，个位上的(\d+)错写成了(\d+)'}
            assert tuple(numeric)==re.search(conditions[q],raw).groups()
        other=dict(q=q2,result=result(hs[q2]),sha=digest(hs[q2]),same=result(hs[q])==result(hs[q2]))
    assert len(matches)==len(z['ce_proof'])
    return matches,other

def modify(t,z,r):
    i=r['i']
    assert t['i']==z['i']==i and z['proof']['old']==r['old']
    def edit(text,pair):
        a,b=pair
        if a=='-':return text
        assert text.count(a)==1 and text.index(a)<100 and a!=b,(i,a)
        return text.replace(a,b,1)
    ce=edit(z['R3'],r['ce']);te=edit(z['T3'],r['te'])
    assert ce!=z['R3']and (te!=z['T3'])==(r['kind']!='编号')
    assert te.split('两题联系：')[1]==z['T3'].split('两题联系：')[1]
    assert ce.endswith(z['R3'].split(r['ce'][0])[1])
    matches,other=check_anchors(t,z,ce,te,r)
    check=validate(t,dict(z,R3=ce,T3=te))
    delta=edits(z['R3'],ce);td=edits(z['T3'],te)
    assert rebuild(z['R3'],delta)==ce and rebuild(z['T3'],td)==te
    return dict(i=i,kind=r['kind'],R3=ce,T3=te,why=r['why'],old=r['old'],ce_diff=delta,teacher_diff=td,
            original_ce=digest(z['R3']),original_teacher=digest(z['T3']),source_record=digest(z['proof']['record']),
            matches=matches,other=other,check=check)

def audit_anchors():
    rules=specs()
    raw=cases();draft=R/'repair01/draft.jsonl'
    assert sha(draft)==read(draft.parent/'manifest.json')['draft']
    available=rows(draft)
    subjects=[];fix=[];jobs=[];texts=[];mapping=[]
    bank={v['q']:v for v in rows(R/'math01/results.jsonl')}
    prior=rows(R/'blind2/texts.jsonl')
    original=rows(R/'blind2/map.jsonl')
    for t,z,o,old in zip(raw,available,prior,original,strict=True):
        i=t['i']
        assert i==z['i']==o['i']==old['i'] and z['R3']==o['R3'] and z['T3']==o['T3']
        hs=events(t)
        refs=[w['old'] for w in z['ce_proof']]
        found=[n for n in refs+[t['q']] if re.search(r'(?<!\d)'+n+r'(?!\d)',z['R3'])]
        rule=rules.get(i)
        assert bool(found)==bool(rule and rule['kind']=='编号'),(i,found)
        item=dict(i=i,q=t['q'],references=refs,visible=list(hs),printed_numbers=found,
             action=rule['kind']if rule else '沿用选项补查'if i in (37,74)else '保留')
        subjects.append(item)
        if not rule:continue
        s=modify(t,z,rule)
        fix.append(s)
        new=dict(R0=t['R0'],T0=t['T0'],R3=s['R3'],T3=s['T3'])
        assert all(new[k]==o[k] for k in ('R0','T0'))
        j,m=blind(t,new,bank[t['q']],True)
        assert j['i']==m['i']==i and m['key']==old['key'] and m['map']==old['map']
        jobs.append(j);texts.append(dict(i=i,**new));mapping.append(m)
    assert sum(len(v['visible'])for v in subjects)==309
    assert sum(len(v['references'])for v in subjects)==123
    assert sum(bool(v['references'])for v in subjects)==118
    assert [a['i']for a in fix if a['other'] and not a['other']['same']]==[14,79]
    return dict(subjects=subjects,changes=fix,jobs=jobs,texts=texts,mapping=mapping)

def freeze_changes(write=False):
    rec=audit_anchors()
    d=R/TAG
    if write:d.mkdir()
    assert d.is_dir()
    m=dict(base=sha(R/'blind2/manifest.json'),rules=sha(SRC/'judge.py'),specs=sha(SPEC),plan=sha(PLAN),
           input=sha(R/'source01/cases.jsonl'),math=sha(R/'math01/results.jsonl'),calls=len(rec['jobs']),
           scan=128,references=123,teachers_edited=sum(bool(v['teacher_diff']) for v in rec['changes']),
           identifiers=7,ambiguous=8,interpretation='补查只用于交付核验，不替代第二轮同口径比较')
    for k,v in rec.items():
        p=d/(('map' if k=='mapping' else k)+'.jsonl')
        if write:freeze(d,p.name,v)
        assert rows(p)==v
        m[k]=sha(p)
    if write:freeze(d,'manifest.json',m)
    assert read(d/'manifest.json')==m
    return m

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='pending':
        vs,fail=votes(TAG)
        for i,r in vs.items():print(i,[(k,raw(r[k]),r[k]['issues']) for k in A2])
        print('valid',len(vs),'failed',fail)
    elif sys.argv[1]=='verify':print(freeze_changes()['calls'])
    elif sys.argv[1]=='freeze':print(freeze_changes(True)['calls'])
    else:raise ValueError(sys.argv[1])
