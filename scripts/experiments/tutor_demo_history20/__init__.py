"""Audit historical claims in the text actually used to teach the two policies."""
from collections import Counter, defaultdict
import json, re
from pathlib import Path
from ..tutor_loss20 import O, R as ORIG, DK, NEXT, rows, lines, dump, read, sha

ROOT = O / "tutor_demo_history20_20261220_r1"
SPEC = Path(__file__).with_name("判据.md")
PROOFS = ORIG / 'rebuild01'
SOURCE = [DK/'continue01',DK/'demo01',NEXT/'a02',NEXT/'b02']
CODE = [Path(__file__), Path(__file__).with_name("__main__.py")]


def prepare():
    manifests = {}
    targets = []
    for d in SOURCE:
        p = d/'payload/fit.jsonl'
        meta = read(d/'verified.json')
        g = read(d/'payload/bind.json')
        assert meta['steps']==32 and g['sha']['fit.jsonl']==sha(p)
        manifests[str(d)] = dict(fit=sha(p),bind=sha(d/'payload/bind.json'),proof=sha(d/'verified.json'))
        items = rows(p)
        assert len(items)==len(set(row['id'] for row in items))==128
        targets.append(items)
    z=read(PROOFS/'verified.json')
    assert z['fit']==manifests[str(NEXT/'a02')]['fit']
    assert z['files']['fit.jsonl']==sha(PROOFS/'fit.jsonl')
    assert read(PROOFS/'summary.json')['fit']['exact_cards']==128
    cards=rows(PROOFS/'fit.jsonl')
    compare=[]
    pairs=defaultdict(list)
    for i,(a,b,c,d,h) in enumerate(zip(*targets,cards,strict=True),1):
        assert a=={k:v for k,v in c.items() if k!='teacher'}
        assert b=={k:v for k,v in d.items() if k!='teacher'}
        assert c['teacher']==d['teacher']
        assert a['id']==b['id']==h['id'] and a['public']==b['public']
        x=a['public'][1]['content']
        qid=x.split('[')[1].split(']')[0]
        assert qid==h['qid'] and h['n']==199
        card=json.loads(x.split('学情记录\n')[1].split('\n')[0])['可引用历史']
        assert h['visible']==len(card)
        time=x.split('\n时间: ')[1].splitlines()[0]
        comparison = a["content"]!=b["content"]
        old=[]
        for t in card:
            ref=t.split('[')[1].split(']')[0]
            result=t.split('结果: ')[1].strip()
            assert ref!=qid and t.split('\n时间: ')[1].splitlines()[0]<time
            assert result in ['正确','错误']
            old.append(dict(num=ref,statement=t.split('\n知识点: ')[0],outcome=result))
            if comparison:
                pairs[(qid,ref)].append(dict(i=i,result=result))
        compare.append(dict(i=i,qid=qid,replaced=comparison,image='-image_' in x.split('\n学情记录')[0],
                            source=old,content=b['content']))
    examples=[dict(current=q,previous=k,people=v) for (q,k),v in pairs.items()
              if len(set(u['result'] for u in v))>1]
    active=[r for r in compare if r['replaced']]
    assert len(active)==115 and sum(x['image'] for x in active)==42 and len(examples)==7
    return (dict(fit=manifests,rebuild=sha(PROOFS/'verified.json'),rule=sha(SPEC)),compare,examples)


def score(data,labels):
    active=[r for r in data if r['replaced']]
    assert len(active)==len(labels)==115
    out=[]
    for r,label in zip(active,labels,strict=True):
        num,word,why=label.split(' ',2)
        assert int(num)==r['i'] and re.fullmatch(r'[SXIN][ABO]',word) and why.strip(), label
        a,b=word
        if b!='O':
            assert why.split('｜')[0] in r['content'] and len(why.split('｜')[0])>=4, label
        out.append(dict(**r,status=a,procedure=b,reason=why))
    return out


def summarize(rows_):
    return dict(n=len(rows_),status=dict(Counter(z['status'] for z in rows_)),
                procedure=dict(Counter(z['procedure'] for z in rows_)),
                ids={name:[z['i'] for z in rows_ if z['procedure']==name] for name in 'AB'},
                cases_with_explicit_id=sum(bool(re.search(r'\[[0-9]+\]',z['content'])) for z in rows_))
