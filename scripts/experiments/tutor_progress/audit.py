"""Independent replay of the temporal restrictions, outputs and committee decisions."""
import sys,math,hashlib,json
import numpy as np
from collections import Counter,defaultdict
from pathlib import Path
from ..tutor_repair.task import rows,write,read,digest,date,q,split,H
from .replay import SRC,unpack
from .claims import OLD
def raw(r):
    tags=r.rsplit('知识点: ',1)[1].splitlines()[0]
    return date(r),q(r),r.endswith('结果: 正确'),tuple(x.strip() for x in tags.split(',') if x.strip())
def proof(root,out):
    out.mkdir()
    inp=root/'input01'
    meta=read(inp/'people.json')
    assert Counter(v['group'] for v in meta.values())==dict(fit=300,g1=40,g2=40,g3=40,dev=140)
    events={}
    peers=defaultdict(list)
    for fname in ['sft_legacy','dev_prompts']:
        for s in rows(SRC/(fname+'.jsonl')):
            u=s['sample_id'].split('||')[0]
            cur,h=unpack(s)
            assert meta[u]['cut']==date(cur) and meta[u]['id']==s['sample_id']
            assert (meta[u]['group']=='dev')==(fname=='dev_prompts')
            before=[raw(z) for z in h if date(z)<date(cur)]
            events[u]=before
            if meta[u]['group']=='fit':
                for w,k,y,_ in before:peers[k].append((w,y))
    assert len(events)==560
    audit=Counter()
    expected=set()
    for u,allrows in events.items():
        past=set()
        counts=Counter((t,k) for t,k,y,s in allrows)
        for i,(t,k,y,s) in enumerate(allrows):
            if k not in past and counts[t,k]==1 and len(s)>=2:
                prev=[r for r in allrows[:i] if r[0]<t]
                if len(prev)>=10 and any(v[2] and v[3][:2]==s[:2] for v in prev):expected.add((u,i))
            past.add(k)
    people=set()
    zeros=0
    for line in (inp/'attempts.jsonl').open(encoding='utf8'):
        row=json.loads(line)
        u,i=row['u'],row['pos']
        expected.remove((u,i))
        t,k,y,s=events[u][i]
        assert (t,k,y,s[:2])==(row['when'],row['key'],row['y'],tuple(row['topic']))
        old=events[u][row['source_pos']]
        assert old[0]<t and old[1]!=k and old[1]==row['old'] and old[2] and old[3][:2]==s[:2]
        prev=[v for v in events[u] if v[0]<t]
        assert len(prev)==row['prior']
        topic=[r for r in prev if r[3][:2]==s[:2]]
        assert len(topic)==row['n_topic'] and row['pfa']==(1+sum(r[2] for r in topic))/(len(topic)+2)
        assert old[0]==max(z[0] for z in topic if z[2])
        earlier=[v for w,v in peers[k] if w<t]
        off=5+5*8
        assert math.isclose(row['features'][off],math.log1p(sum(earlier)))
        assert math.isclose(row['features'][off+1],math.log1p(len(earlier)-sum(earlier)))
        audit[row['group']]+=1
        if row['group']=='dev' and row['month']==202105 and not earlier:
            zeros+=1;people.add(u)
    assert not expected and sum(audit.values())==69829
    dev=rows(root/'score01/dev.jsonl')
    may=[r for r in dev if r['month']==202105]
    score=read(root/'score01/summary.json')['202105']
    gates=read(root/'score01/gates.json')
    assert not any(z['passed'] for z in gates)
    assert len(may)==score['n']==1529
    for k,v in score['arms'].items():
        loss=defaultdict(list)
        for r in may:
            p=r['p'][k]
            loss[r['u']].append(-math.log(p if r['y'] else 1-p))
            assert r['p']['base']==r['p']['inherited']
        assert abs(np.mean([np.mean(x) for x in loss.values()])-v['person'])<1e-10
        kept=sorted(may,key=lambda r:-r['p'][k])[:764]
        assert v['top_error']==sum(not r['y'] for r in kept)
    special=[v for v in may if not any(w<v['when'] for w,_ in peers[v['key']])]
    write(out/'unseen.json',dict(n=zeros,people=len(people),right=sum(r['y'] for r in special),
          scores={k:float(np.mean([-math.log(r['p'][k] if r['y'] else 1-r['p'][k]) for r in special]))
                  for k in score['arms']} if special else {}))
    original={r['row']:r for r in rows(OLD/'archive01/responses.jsonl')}
    diff=Counter()
    edited=Counter()
    cross=[]
    raws=rows(root/'scope01/all.jsonl')
    pilot=rows(OLD/'free01/responses.jsonl')
    texts={(r['i'],r[k]['text']) for k in ('start','live','fixed','ce','random') for r in pilot}
    assert len(raws)==2626
    for r in raws:
        old=original[r['row']]
        assert old['text']==r['body'] and old['i']==r['i'] and (r['i'],r['body']) not in texts
        for k,rec in r['arms'].items():
            text=rec['text']
            assert len(text)==len(r['body'])
            assert [(a,b) for a,b in zip(r['body'],text) if a!=b]==[('刚','之'),('才','前')]*len(rec['changed'])
            edited[k]+=int(text!=r['body'])
        if r['arms']['joined']['changed'] and not r['arms']['none']['metric']['remote']:cross.append((r['i'],r['row']))
    assert len(cross)==10
    results=dict(verified=True,counts=audit,may=len(may),no_prior_peer=zeros,edited=edited,ambiguous=cross,
        digests={str(f.relative_to(root)):digest(f) for f in root.glob('*/*.json*') if f.parent!=out})
    write(out/'summary.json',results)
    print(audit,len(may),zeros,edited,len(cross))
if __name__=='__main__':proof(Path(sys.argv[1]),Path(sys.argv[2]))
