"""Natural opposite outcomes, preserving both original time stamps and exercises."""
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
import json,random,hashlib,sys
from ..tutor_repair.task import q,date,split,facts,rows,write,add,digest,H
from ..study_cards.classifier_content import unpack

def grade_key(t):
    return t.split('知识点: ')[-1].splitlines()[0].split(', ')

def depth(a,b):
    k=0
    for x,y in zip(grade_key(a),grade_key(b)):
        if x!=y:break
        k+=1
    return k

def body(t):return t.rsplit('时间: ',1)[0].strip()
def thash(s):return hashlib.sha256(s.encode()).hexdigest()

def inventory(pairs):
    return dict(blocks=len(pairs),pairs=len({tuple(sorted(r['ids'])) for r in pairs}),
        students=len({x for r in pairs for x in r['ids']}),questions=len({r['cur'] for r in pairs}),
        old=len({x for r in pairs for x in r['old']}),same_module=sum(min(r['depth'])>=1 for r in pairs),
        at_least_one_module=sum(max(r['depth'])>=1 for r in pairs))

def index(public,source):
    lookup={x['sample_id']:x for x in source}
    assert len(public)==len(lookup)
    entries={}
    for pub in public:
        key=pub['id']
        cur,h=unpack(lookup[key])
        assert len(h)==199 and cur==split(pub)[0]
        count=Counter(map(q,h))
        allow={q(u):u for u in h if date(u)<date(cur) and count[q(u)]==1 and q(u)!=q(cur)}
        assert all(u.endswith(('结果: 正确','结果: 错误')) for u in allow.values())
        entries[key]=dict(cur=cur,items=allow,pub={k:pub[k] for k in ['id','public','prediction']},
          ties=sum(date(t)==date(cur) for t in h))
    return entries

def candidates(index,blocked):
    by_q=defaultdict(list)
    for uid,r in index.items():by_q[q(r['cur'])].append(uid)
    for cur,students in sorted(by_q.items()):
        for i,j in combinations(sorted(students),2):
            a,b=index[i],index[j]
            assert body(a['cur'])==body(b['cur'])
            x,y=a['items'],b['items']
            ab=[[],[]]
            for v in sorted(x.keys()&y.keys()-blocked):
                if body(x[v])!=body(y[v]) or x[v][-2:]==y[v][-2:]:continue
                ab[int(x[v].endswith('正确'))].append(v)
            for r in ab[1]:
                for s in ab[0]:
                    rank=thash('|'.join([i,j,r,s]))
                    yield dict(ids=[i,j],cur=cur,old=[r,s],depth=[depth(a['cur'],x[v]) for v in [r,s]],
                        tied=bool(a['ties'] or b['ties']),rank=rank)

def select(data,n):
    choices=defaultdict(list)
    for r in data:choices[r['cur']].append(r)
    out=[]
    for k,items in choices.items():
        used=Counter()
        for _ in range(min(n,len(items))):
            chosen=min(items,key=lambda r:(-min(1,min(r['depth'])),-min(1,max(r['depth'])),
               sum(used[v] for v in r['ids']+r['old']),-min(r['depth']),-sum(r['depth']),r['tied'],r['rank']))
            used.update(chosen['ids']+chosen['old'])
            out.append(chosen)
            items.remove(chosen)
    return out

def build(view,ix):
    # Both students see the same old exercises in exactly the same order.
    # The matching sign is never recorded in the student messages.
    keys=sorted(view['old'])
    if int(view['rank'][1],16)%2:keys.reverse()
    pair=[]
    for uid in view['ids']:
        src=ix[uid]
        pub=src['pub']
        current,card,tail=split(pub)
        card[H]=[src['items'][v] for v in keys]
        text="当前题\n"+current+"\n学情记录\n"+json.dumps(card,ensure_ascii=False)+"\n预测诊断："+tail
        x=dict(pub,public=[pub['public'][0],dict(pub['public'][1],content=text)])
        assert facts(x)[0]==view['cur']
        pair.append(x)
    if int(view['rank'][2],16)%2:pair.reverse()
    assert facts(pair[0])[1]==facts(pair[1])[2] and len(facts(pair[0])[1])==1
    return dict(key=view['rank'],cases=pair)

def run(root,out):
    out.mkdir()
    gold=root/'gold_evidence_first/inputs_v1'
    src=root/'grounded_opd_bupt_20261215_r1/panel01/inputs'
    prev=root/'tutor_repair_20261216_r1'
    xs=rows(src/'sft420.jsonl')
    ds=rows(prev/'panel02/dev.jsonl')
    train=index(xs,rows(gold/'sft_legacy.jsonl'))
    dev=index([r['A'] for r in ds],rows(gold/'dev_prompts.jsonl'))
    assert len(train)==420 and len(dev)==140
    assert not {k.split('||')[0] for k in train}&{k.split('||')[0] for k in dev}
    qs=lambda d:{q(r['cur']) for r in d.values()}
    assert not qs(train)&qs(dev)
    # Match the reserved development exercises first. Only IDs are used to exclude train overlaps.
    dev_options=list(candidates(dev,qs(train)|qs(dev)))
    d=select(dev_options,4)
    dev_old={j for r in d for j in r['old']}
    opts=list(candidates(train,qs(train)|qs(dev)|dev_old))
    eligible=select(opts,10)
    order=sorted({t['cur'] for t in eligible},key=lambda x:thash('qgroup1216/'+x))
    parts={'dev':d}
    for name,keys in [('smoke',order[:2]),('admit',order[2:10]),('gate',order[10:18]),
                       ('r1',order[18::3]),('r2',order[19::3]),('r3',order[20::3])]:
        parts[name]=[x for x in eligible if x['cur'] in keys]
    used=set()
    for key,v in parts.items():
        assert not used&{r['cur'] for r in v}
        used.update(r['cur'] for r in v)
        for r in v:
            add(out/(key+'.jsonl'),build(r,dev if key=='dev' else train))
    for x in ds:add(out/'original.jsonl',x['A'])
    summary={k:inventory(v) for k,v in dict(parts,all_train=opts,all_dev=dev_options).items()}
    write(out/'metadata.json',parts)
    write(out/'manifest.json',dict(stats=summary,files={p.name:digest(p) for p in out.glob('*.jsonl')},
        sources={str(p.relative_to(root)):digest(p) for p in [src/'sft420.jsonl',prev/'panel02/dev.jsonl',
                     gold/'sft_legacy.jsonl',gold/'dev_prompts.jsonl']}))
    for k,v in summary.items():print(k,v)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
