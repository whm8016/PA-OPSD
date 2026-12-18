"""Cross-check raw public timestamps and repeat the same audit on six further sources."""
from .chronology import *
from ..dual_transfer import receipts
import re,json
from collections import defaultdict

def stream(p):
    text=p['messages'][1]['content']
    hist,rest=text.split('### CURRENT QUESTION\n')
    current=rest.partition('### MEMORY QUERIES')[0]
    def entries(section):
        # Parse complete event boundaries, independent of the regular unpack function.
        ids=re.findall(r'(?m)^\[([0-9]+)\]\n',section)
        stamps=re.findall(r'(?m)^时间: (\S+)\n结果: (正确|错误)$',section)
        return [(i,datetime.fromisoformat(s),b) for i,(s,b) in zip(ids,stamps,strict=True)]
    [(qid,now,_)]=entries(current)
    timeline=defaultdict(list)
    for i,d,b in entries(hist):
        assert d<=now
        timeline[i].append(d)
    return qid,now,timeline

def replay(t,s,c):
    qid,now,times=s
    good={h.split(']')[0][1:] for h in c if h.endswith('正确')}
    bad={h.split(']')[0][1:] for h in c if h.endswith('错误')}
    refs=[m for m in re.finditer(r'\[([0-9]+)\]',t) if m[1]!=qid]
    i=refs[0][1] if refs else None
    hit=i in good-bad
    recent='刚才' in t[:refs[0].start()][-15:] if refs else False
    old=[d for d in times[i] if d!=now]
    delta=(now-max(old)).total_seconds() if old else None
    tie=times[i].count(now)
    conflict=recent and bool(old) and delta>=24*3600 and not tie
    return dict(first=i,full=delta,tied=tie,just=recent,hit=hit,stale=conflict,clean=hit and not conflict)

def run(out):
    out.mkdir()
    p=BASE/'clock02'
    assert verify(p)['source']==sha(src/data.DEV_PROMPTS)
    prev=read(p/'checked.jsonl');old=read(PACK/'public.jsonl')
    m=PREV/'pack01';verify(m)
    new=read(m/'all.jsonl')
    names=list(NAMES)+list(receipts.NAMES[1:])
    assert names[-2]=='sft314'
    names[-2]='aug314'
    assert len(set(names))==12
    cases=[];verified=0
    for r,x,u,v in zip(read(src/data.DEV_PROMPTS),old,prev,new,strict=True):
        assert r['sample_id']==x['id']==u['id']==v['id'] and u['uniform']['text']==v['texts'][0]
        s=stream(r);assert s[0]==u['q']==v['qid']
        c=json.loads(x['public'][1]['content'].split('学情记录\n')[1].split('\n预测诊断')[0])['可引用历史']
        cur,hist=packet.tb.cc.unpack(dict(sample_id=r['sample_id'],messages=r['messages'][:2]))
        for a,t in zip(names,x['texts']+v['texts'][1:],strict=True):
            if a not in u:u[a]=check(x,t,hist)
            k=replay(t,s,c);assert t==u[a]['text'] and {z:u[a][z] for z in k}==k,(u['j'],a,k)
            verified+=1
        cases.append(u)
    assert verified==1680
    write(out/'all.jsonl',cases)
    pairs=[('swap','repeat'),('evidence','teacher'),('consistent314','aug314')]
    # Random-augmentation SFT 314 is a distinct source, and is explicitly disambiguated above.
    result={a:summary(cases,(a,b),[(a,b)]) for a,b in pairs}
    save(out/'stats.json',result)
    values,ledger=receipts.attach(new)
    write(out/'scores.jsonl',values);save(out/'ledger.json',ledger)
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    items=[]
    for key in ('train','held'):
        for x in read(BASE/'panel01'/(key+'.jsonl')):
            for v in x['options']:
                t=v['text'];w=tok.decode(v['tokens'][:x['k']])
                assert t.startswith(w) or w.endswith('�')
                ref=next(m for m in REF.finditer(t) if m[1]!=x['q'])
                cur,card,_=split(x)
                times=[date(z) for z in card[H] if q(z)==ref[1]]
                sec=(datetime.fromisoformat(date(cur))-datetime.fromisoformat(max(times))).total_seconds()
                before=t[:ref.start()][-15:]
                assert '刚才' not in before or '刚才' in w
                items.append(dict(id=x['id'],split=key,source=v['src'],prefix=w,before=before,seconds=sec,
                    stale='刚才' in before and sec>=86400,additional='刚才' in tok.decode(v['tokens'][x['k']:]),k=x['k']))
    write(out/'training.jsonl',items)
    save(out/'done.json',dict(n=verified,hashes={f.name:sha(f) for f in out.iterdir()},checked=sha(p/'done.json'),
        entry=sha(Path(__file__)),plan=sha(BASE/'时间复核约定.md'),api=0))
    print(verified,Counter((v['split'],v['stale'],v['additional']) for v in items))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
