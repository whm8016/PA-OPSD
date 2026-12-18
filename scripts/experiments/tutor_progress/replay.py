"""Build episodes from actual completed histories. Reveal all tied attempts together."""
from pathlib import Path
import sys,re,math
from collections import defaultdict, Counter
from datetime import datetime
from itertools import groupby
import hashlib
from ..tutor_repair.task import q,date,write,rows,digest,add
from ..study_cards.classifier_content import unpack
SRC=Path('outputs/pa_opsd/gold_evidence_first/inputs_v1')
def hashed(text):return hashlib.sha256(text.encode()).hexdigest()
def ts(z):return (datetime.fromisoformat(z)-datetime(2020,1,1)).total_seconds()
def metadata(t):
    datepart=date(t)
    assert t.endswith(('结果: 正确','结果: 错误'))
    a,b=t.rsplit('\n时间: ',1)[0].rsplit('\n知识点: ',1)
    tags=tuple(s.strip() for s in b.split(',') if s.strip())
    # Raw IDs are used for grouping only, never as numeric features.
    stem=a.split('\n',1)[1]
    return dict(key=q(t),when=datepart,ts=ts(datepart),month=int(datepart[:4]+datepart[5:7]),
                topic=tags[:2],tags=tags,chars=len(stem),image=int('image_' in stem),
                choice=int('单选' in stem),number=len(re.findall(r'\d+',stem)),
                y=int(t.endswith('正确')))
def read_source():
    people={}
    paths=[SRC/'sft_legacy.jsonl',SRC/'dev_prompts.jsonl']
    events=[]
    parts={}
    for split,path,n in zip(('fit','dev'),paths,(420,140)):
        raw=rows(path)
        assert len(raw)==n
        order=sorted(r['sample_id'] for r in raw)
        order.sort(key=lambda k:hashed('1216/'+k.split('||')[0]))
        for i,r in enumerate(raw):
            key=r['sample_id']
            cut,h=unpack(r)
            u=key.split('||')[0]
            assert len(h)==199 and u not in people
            rank=order.index(key)
            group='dev' if split=='dev' else 'fit' if rank<300 else 'g'+str((rank-300)//40+1)
            z=[metadata(t) for t in h]
            assert all(a['ts']<=b['ts'] for a,b in zip(z,z[1:])) and z[-1]['ts']<=ts(date(cut))
            people[u]=dict(id=key,group=group,idx=i+1,cut=date(cut),cur=q(cut),same=sum(t['when']==date(cut) for t in z))
            parts.setdefault(split,set()).add(q(cut))
            for j,t in enumerate(z):
                if t['when']<date(cut):events.append(dict(**t,u=u,group=group,pos=j,idx=i+1))
    assert not parts['dev']&parts['fit']
    return people,sorted(events,key=lambda z:(z['ts'],z['u'],z['key'],z['pos'])),{str(f):digest(f) for f in paths}

def keys(t):
    u,k,s,p=t['u'],t['key'],t['tags'],t['topic']
    return [('all',u),('area',u,s[:1]),('topic',u,p),('fine',u,s[:3]),('tags',u,s),
        ('item',k),('peertopic',p),('peerfine',s[:3])]
def stats(prev,z):
    n=len(prev)
    if not n:return [0,0,.5,.5,.5,.5,-1,-1]
    assert prev[-1]['ts']<z['ts']
    wins=prev[-1]['cum']
    last=prev[-1]
    def acc(k):
        size=min(n,k)
        return (wins-(prev[n-size-1]['cum'] if n>size else 0)+1)/(size+2)
    return [math.log1p(wins),math.log1p(n-wins),(wins+1)/(n+2),acc(3),acc(10),last['y'],
        math.log1p((z['ts']-last['ts'])/86400),math.log1p((z['ts']-prev[0]['ts'])/86400)]
def stream(events):
    seen=set()
    hist=defaultdict(list)
    for at,batch in groupby(events,key=lambda r:r['ts']):
        b=list(batch)
        counts=Counter((r['u'],r['key']) for r in b)
        for r in b:
            uk=(r['u'],r['key'])
            if uk in seen or counts[uk]>1 or len(r['topic'])!=2:continue
            source=[hist[t] for t in keys(r)]
            if len(source[0])<10 or not source[2] or not source[2][-1]['cum']:continue
            recent=next(t for t in reversed(source[2]) if t['y'])
            assert recent['key']!=r['key'] and recent['ts']<at
            feats=[math.log1p(r['chars']),r['image'],r['choice'],r['number'],len(r['tags'])]
            for prior in source:feats+=stats(prior,r)
            rec={k:r[k] for k in ['u','group','idx','pos','month','when','key','topic','y']}
            yield dict(**rec,prior=len(source[0]),old=recent['key'],source_pos=recent['pos'],
                       gap=(at-recent['ts'])/86400,n_topic=len(source[2]),same_last=source[2][-1]['y'],
                       pfa=feats[5+2*8+2],features=feats)
        for r in b:
            seen.add((r['u'],r['key']))
            for i,k in enumerate(keys(r)):
                if i>=5 and r['group']!='fit':continue
                h=hist[k]
                h.append(dict(ts=at,y=r['y'],cum=(h[-1]['cum'] if h else 0)+r['y'],pos=r['pos'],key=r['key']))

def run(out):
    out.mkdir()
    people,ev,files=read_source()
    write(out/'people.json',people)
    n=Counter()
    with (out/'attempts.jsonl').open('x',encoding='utf8') as f:
        import json
        for t in stream(ev):
            n[t['group']+':'+str(t['month'])]+=1
            print(json.dumps(t,ensure_ascii=False,allow_nan=False),file=f)
    write(out/'manifest.json',dict(n=n,records=len(ev),files=files,config=digest(__file__),
                                   sha=digest(out/'attempts.jsonl')))
    print(len(ev),sum(n.values()),dict(n))
if __name__=='__main__':run(Path(sys.argv[1]))
