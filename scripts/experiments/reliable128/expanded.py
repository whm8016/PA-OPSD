"""Supplementary, post hoc check of card mismatches against the larger 199-event history.
Do not send these extra records to the author, judge, CE target or teacher.
"""
from . import *
from ..dk_teacher128.evidence import raw,date,result
from .guard import events
from .arbiter import reviewer,notes,apply_reading
from collections import Counter
from datetime import datetime
import re

def key(h):return h.splitlines()[0][1:-1]

def archive_full():
    assert sha(raw/'manifest.json')=='4b7b40c22d66b22872e5d9be1bf168c4329cf480b29eb4c10f338b96d6178598'
    file=raw/'sft_legacy.jsonl'
    assert sha(file)==read(raw/'manifest.json')['files'][file.name]
    refs={x['sample_id']:x['messages'][1]['content'] for x in rows(file)}
    assert len(refs)==420
    for t in cases():
        v=refs[t['id']].split('### MEMORY QUERIES')[0]
        h,cur=v.split('### CURRENT QUESTION')
        when=date(t['header'])
        assert key(cur.strip())==t['q'] and date(cur)==when
        records=[u.strip() for u in re.split(r'(?m)(?=^\[\d+\]\s*$)',h)[1:]]
        early=sorted([u for u in records if date(u)<when],key=date,reverse=True)
        ties=[u for u in records if date(u)==when]
        for u in records:
            assert (datetime.fromisoformat(date(u))<datetime.fromisoformat(when))==(date(u)<when)
            assert result(u) in ('正确','错误')
        assert len(early)==t['strict'] and len(ties)==t['same'] and len(early)+len(ties)==len(records)==199
        visible=Counter(events(t).values())
        assert not visible-Counter(early)
        assert all(visible[u]==1 for u in visible)
        assert sum(visible.values())==len(t['history'])
        yield t,early,ties

def read_witness():
    covered={}
    for s in (SRC/'expanded.tsv').read_text('utf8').splitlines():
        i,role,status,refs,why=s.split(' ',4)
        assert status in ('earlier','tied','unclear','conflict')
        for k in ('RT' if role=='B' else role):
            field=(int(i),k+'0')
            assert field not in covered
            covered[field]=(status,refs.split(','),why)
    return covered

def resolve_item(t,early,ties,sign):
    q,s=sign[:-1],sign[-1]
    assert q.isdigit() and s in '+-=!'
    group=early if s in '+-' else ties
    positive=s in '+='
    matches=[u for u in group if key(u)==q and (result(u)=='正确')==positive]
    assert matches,(t['i'],sign)
    h=matches[0]
    return dict(question=q,record=h,sha=digest(h),status=result(h),time=date(h),
        scope='early' if s in '+-' else 'tied',visible=h in t['history'],matching_events=len(matches))

def check_rationale(i,a,b):
    # Independently verify selected run-length and contradiction claims.
    seq={8:('3816 3815 3814 3813 3812','正确'),58:('2388 1318 1319 2274','正确'),
        72:('185 186 187','正确'),113:('2194 2195 2196','错误')}
    if i in seq:
        v,r=seq[i];k=v.split()
        assert sorted(key(x) for x in a[:len(k)])==sorted(k)
        assert date(a[len(k)])<date(a[len(k)-1])
        assert all(result(x)==r for x in a[:len(k)])
    if i==89:
        xs=[u for u in a if date(u) in sorted(set(map(date,a)),reverse=True)[:2]]
        assert len(xs)>=5 and all(result(x)=='正确' for x in xs)
        assert all('平行四边形' in x for x in xs)
    if i==54:
        recent=[result(x) for x in a if date(x)==date(a[0])]
        assert '正确' in recent and '错误' in recent
    if i==61:assert list(map(key,a[:2]))==['4144','4143']
    if i==46:assert any('图形数独'in u for u in a if key(u)=='4133')
    if i==73:assert any('长方形周长'in u for u in a if key(u)=='1320')
    if i in (63,74,108):assert any(key(u)=='1531' and '帐篷'in u for u in b)

def trace(labels):
    detail=[]
    outside=[]
    witness=read_witness()
    report={}
    for t,early,ties in archive_full():
        i=t['i']
        check_rationale(i,early,ties)
        h=events(t)
        row=dict(i=i,source=t['source'],q=t['q'],current=date(t['header']),early=len(early),tie=len(ties),
                 early_sha=digest(early),tie_sha=digest(ties),visible=list(h),findings={},explicit=[])
        for k in ('R0','T0'):
            if 'H' in labels[i][k]:
                status,signs,why=witness.pop((i,k))
                evidence=[resolve_item(t,early,ties,w) for w in signs]
                if status=='earlier':assert all(x['scope']=='early' for x in evidence)
                if status=='tied':assert all(x['scope']=='tied' for x in evidence)
                row['findings'][k]=dict(status=status,why=why,evidence=evidence)
            # The advisory list in the last part of teacher notes is not attributed to the learner.
            s=t[k].split('请按给定学情')[0]
            if k=='T0':s=s.split('教学示范中可参考的片段（仅供备课）')[-1]
            refs=set(re.findall(r'[\[【]\s*(\d+)\s*[\]】]',s))-{t['q']}
            for q in sorted(refs):
                matches=[u for u in early if key(u)==q]
                same=[u for u in ties if key(u)==q]
                category=('visible' if q in h else 'earlier' if matches else 'tied' if same else 'absent')
                ref=dict(i=i,k=k,q=q,category=category,early=len(matches),tie=len(same),source=t['source'])
                row['explicit'].append(ref)
                if category!='visible':outside.append(ref)
        detail.append(row)
    assert not witness,witness
    for k in ('R0','T0'):
        report[k]={}
        for src in ['all','DK','expert']:
            z=[r['findings'][k]['status'] for r in detail if k in r['findings'] and (src=='all' or r['source']==src)]
            report[k][src]=dict(n=len(z),**Counter(z))
    all_refs=[u for row in detail for u in row['explicit']]
    report.update(full=sum(t['early']+t['tie'] for t in detail),early=sum(t['early'] for t in detail),
               ties=sum(t['tie'] for t in detail),n=len(detail),visible=sum(len(t['visible']) for t in detail),
               explicit={'per_role':{k:dict(Counter(v['category'] for v in all_refs if v['k']==k)) for k in ('R0','T0')},
                'outside':outside,'n_people':len({u['i']for u in outside}),'sources':dict(Counter(v['source']for v in outside))},
               source_file=sha(raw/'sft_legacy.jsonl'),supplement=sha(SRC/'expanded.tsv'))
    return detail,report

if __name__=='__main__':
    b=reviewer()
    for (i,k),v in notes(1).items():b[i][k]=apply_reading(b[i][k],v['action'])
    detail,c=trace(b)
    print(c['R0'],c['T0'],c['explicit']['per_role'],c['explicit']['n_people'],c['explicit']['sources'])
