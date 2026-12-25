"""Supplemental opportunities from deployment-visible items only. Never an input to training or judging."""
from . import R,S,sha,rows,lines,dump,read,card,header,qid
from .plan import DATA,verify
from ..grounded42.readout import normalize
import sys,re
from collections import Counter
from statistics import mean
RULE=R/'历史机会核对.md'
TYPES={'S':'同一关系','R':'调换所求','C':'条件变化','P':'共用一步','N':'未找到直接关系','I':'待核图文','X':'无可引记录'}

def question(s):
    s=s.split('知识点:')[0].strip()
    return normalize(s.replace('当前题\n','')).replace('\u200d','')
def pack(tag):
    verify()
    dest=R/tag;dest.mkdir()
    ls=rows(DATA/'dev.jsonl')
    items=[]
    for i,v in enumerate(ls,1):
        old={}
        for s in sorted(card(v)['可引用历史'],key=lambda t:t.rsplit('时间: ',1)[-1]):
            key=s.splitlines()[0].strip('[]')
            entry=old.setdefault(key,dict(text=question(s),outcomes=[]))
            assert entry['text']==question(s)
            entry['outcomes'].append(s.endswith('正确'))
            entry['ok']=entry['outcomes'][0] if len(set(entry['outcomes']))==1 else None
        assert sum(len(k['outcomes']) for k in old.values())==len(card(v)['可引用历史'])<=4 and qid(v) not in old
        if len(old)<len(card(v)['可引用历史']):
            assert i==118 and old['1315']['outcomes']==[False,True]
        items.append(dict(i=i,q=qid(v),text=question(header(v)),old=old))
    assert len(items)==140
    lines(dest/'cards.jsonl',items)
    dump(dest/'binding.json',dict(data=sha(DATA/'dev.jsonl'),rule=sha(RULE),cards=sha(dest/'cards.jsonl'),api=0))
def seal(tag):
    d=R/tag;v=read(d/'binding.json')
    assert v['data']==sha(DATA/'dev.jsonl') and v['rule']==sha(RULE) and v['cards']==sha(d/'cards.jsonl')
    items=rows(d/'cards.jsonl')
    out={}
    for p in sorted(d.glob('part*.tsv')):
        for line in p.read_text('utf8').splitlines():
            n,code,old,why=line.split('\t');i=int(n);row=items[i-1];h=row['old']
            assert i==row['i'] and i not in out and code in TYPES and why.strip(),(i,code)
            useful=code in 'SRCP'
            assert (not h)==(code=='X') and ((old in h) if useful else old=='-'),(i,code,old,h.keys())
            desc=dict(i=i,q=row['q'],code=code,meaning=TYPES[code],prior=old,related=useful,
                  ok=h[old]['ok'] if useful else None,note=why)
            out[i]=desc
    assert set(out)==set(range(1,141)),sorted(set(range(1,141))-set(out))
    table=[out[i+1] for i in range(140)]
    lines(d/'examples.jsonl',table)
    dump(d/'verified.json',dict(n=len(table),useful=sum(x['related'] for x in table),levels=dict(Counter(x['code'] for x in table)),
        caller='Codex',api=0,rule=sha(RULE),code=sha(__file__),inputs={p.name:sha(p) for p in d.iterdir()}))
    print(read(d/'verified.json')['levels'])
def after(tag,ratings,dest):
    d=R/tag;v=read(d/'verified.json')
    assert v['rule']==sha(RULE) and all(sha(d/k)==s for k,s in v['inputs'].items())
    rate=R/ratings;w=read(rate/'verified.json')
    assert w['verdicts']==sha(rate/'verdicts.jsonl')
    out=R/dest;out.mkdir()
    cases=rows(d/'examples.jsonl')
    labs=rows(rate/'verdicts.jsonl')
    summary={}
    for arm in verify()['arms']:
        ls=[x for x in labs if x['arm']==arm]
        assert all(a['i']==b['i'] and a['q']==b['q'] for a,b in zip(ls,cases,strict=True))
        summary[arm]={}
        for label in ('all','strict'):
            summary[arm][label]={}
            for code,fn in [('all',lambda y:True),('opportunity',lambda y:y['related']),
                       ('others',lambda y:not y['related']),('previous_error',lambda y:y['ok'] is False),
                       ('previous_success',lambda y:y['ok'] is True),('mixed',lambda y:y['related'] and y['ok'] is None)]:
                sub=[a for a,b in zip(ls,cases) if fn(b) and (label=='all' or a['strict'])]
                text=[x for x in sub if not x['image']]
                counts={k:sum(x['local'][k] for x in sub) for k in ('grounded','wrong_facts','B','cites')}
                counts.update({k:sum(x['local'][k] for x in text) for k in ('M','step','cautious_step_link')})
                counts.update(n=len(sub),text=len(text),questions=len({x['q'] for x in sub}),
                    lost=[a['i'] for a in sub if not a['local']['grounded']])
                summary[arm][label][code]=counts
    dump(out/'summary.json',summary)
    dump(out/'verified.json',dict(api=0,inputs=sha(d/'verified.json'),ratings=sha(rate/'verified.json'),summary=sha(out/'summary.json')))
if __name__=='__main__':{'pack':pack,'seal':seal,'after':after}[sys.argv[1]](*sys.argv[2:])
