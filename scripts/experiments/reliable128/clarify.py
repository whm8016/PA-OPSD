"""Freeze the unsubmitted title check with two less ambiguous lead sentences.
The earlier blind4 packet is preserved for exact verification, and never sent.
"""
from . import *
from . import referents
from .guard import validate
from .judge import blind,votes
from .arbiter import A2,raw
from .editor import edits
from .edition import rebuild
import sys
TAG='blind5'
PLAN=R/'新旧题区分补查说明.md'
RULES={
59:('450','2412','“求平行四边形的面积”这道题你以前做过，那次答对了。',
    '之前那道求平行四边形面积的填空题给出了AE、AF和DC的长度，你答对了。',
    '旧题2412是给了三条线段长度的填空题，今天的450是选择题。不要把做过相似题说成做过今天这道题。'),
100:('2284','450','你之前做过“从四个选项中选出平行四边形的面积”这道题，那次答对了。',
    '你之前答对过另一道求平行四边形面积的选择题。',
    '卡上旧题450是选择题，另一道旧题2412是填空题。今天的2284也有四个选项，明确说是“另一道”，不让学生误以为答对过今天的题。')
}

def build():
    assert not list((R/'calls').glob('blind4_*'))
    referents.freeze_changes()
    tr={u['i']:u for u in rows(R/'blind4/changes.jsonl')}
    bank={v['q']:v for v in rows(R/'math01/results.jsonl')}
    items=[];changes=[];jobs=[];mapping=[];texts=[]
    drafts=rows(R/'repair01/draft.jsonl')
    previous={w['i']:w for w in rows(R/'blind4/jobs.jsonl')}
    for t,z,orig in zip(cases(),drafts,rows(R/'blind2/texts.jsonl'),strict=True):
        i=t['i'];v=tr.get(i,z)
        assert i==z['i']==orig['i'] and z['R3']==orig['R3'] and z['T3']==orig['T3']
        lead=v['R3'].split('。')[0]
        items.append(dict(i=i,q=t['q'],old=v.get('old') or (z['proof']or{}).get('old'),
                         lead=lead,that='这道题'in lead,amend=i in RULES))
        if i not in tr and i not in RULES:continue
        if i in RULES:
            now,old,prefix,replace,why=RULES[i]
            assert t['q']==now and z['proof']['old']==old and now!=old
            assert z['proof']['record'] in t['history'] and z['proof']['result']=='正确'
            assert v['R3'].startswith(prefix) and '这道题' in lead
            if i==59:
                assert '填空:'in z['proof']['record'] and '单选:'in t['header']
                assert all(k in z['proof']['record']for k in ('AE','AF','DC'))
            if i==100:
                assert '单选:'in z['proof']['record'] and '单选:'in t['header']
                assert sum('单选:' in r and '平行四边形'in r.split('知识点:')[0]for r in t['history'])==1
            r=replace+v['R3'][len(prefix):];te=v['T3']
            assert r.split('。',1)[1]==z['R3'].split('。',1)[1]
            assert '这道题'not in r.split('。')[0]
            screen=validate(t,dict(z,R3=r,T3=te))
            v=dict(i=i,kind='区分新旧',R3=r,T3=te,why=why,old=old,
                ce_diff=edits(z['R3'],r),teacher_diff=edits(z['T3'],te),
                original_ce=digest(z['R3']),original_teacher=digest(z['T3']),
                source_record=digest(z['proof']['record']),check=screen)
        assert rebuild(z['R3'],v['ce_diff'])==v['R3'] and rebuild(z['T3'],v['teacher_diff'])==v['T3']
        x=dict(R0=t['R0'],T0=t['T0'],R3=v['R3'],T3=v['T3'])
        doc,m=blind(t,x,bank[t['q']],True)
        assert doc['i']==m['i']==i and t['id']not in str(doc)
        if i not in RULES:assert doc==previous[i]
        jobs.append(doc);mapping.append(m);texts.append(dict(i=i,**x));changes.append(v)
    assert len(changes)==16 and set(r['i']for r in changes)==set(tr)|{59}
    return dict(items=items,jobs=jobs,changes=changes,mapping=mapping,texts=texts)

def freeze_changes(write=False):
    result=build()
    d=R/TAG
    if write:d.mkdir()
    assert d.is_dir()
    mark=dict(base=sha(R/'blind2/manifest.json'),prior=sha(R/'blind4/manifest.json'),plan=sha(PLAN),
        code=sha(SRC/'clarify.py'),rules=sha(SRC/'judge.py'),calls=16,unchanged=14,supersedes='blind4',
        amended=sorted(RULES),prior_claims=0,math=sha(R/'math01/results.jsonl'),input=sha(R/'source01/cases.jsonl'))
    for k,v in result.items():
        name=('map'if k=='mapping'else k)+'.jsonl'
        if write:freeze(d,name,v)
        assert v==rows(d/name)
        mark[k]=sha(d/name)
    if write:freeze(d,'manifest.json',mark)
    assert read(d/'manifest.json')==mark
    return mark
if __name__=='__main__':
    assert __debug__
    if sys.argv[1] in ('verify','freeze'):print(freeze_changes(sys.argv[1]=='freeze')['calls'])
    elif sys.argv[1]=='pending':
        new,fail=votes(TAG)
        for i,x in new.items():print(i,[(k,raw(x[k]),x[k]['issues'])for k in A2])
        print(len(new),fail)
    else:raise ValueError(sys.argv[1])
