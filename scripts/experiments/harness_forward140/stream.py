"""Read immutable complete pairs for local review without waiting for the full transfer."""
from .common import *
from ..history_retrieval420.live_gpu import transit
from transformers import AutoTokenizer
from collections import Counter
import re,sys,time,random
out=Path(sys.argv[1])
src=ROOT/'full01_21647'
remote='opsd-bupt/runs/'+ROOT.name+'/'+src.name+'/result/responses.jsonl'
assert sha(ROOT/'admit01/paired.jsonl')==read(ROOT/'admit01/status.json')['paired']
t=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
packet=rows(ROOT/'admit01/paired.jsonl')
frozen=rows(ROOT/'freeze01/local.jsonl')
retain=rows(CTRL/'generate/responses.jsonl')
ssh,_=transit(21647)
dump(out/'config.json',dict(source=sha(Path(__file__)),target=remote,manifest=sha(ROOT/'admit01/paired.jsonl'),
     blocks=14,paired=140,checksum='sha256',blind_per_student=True))
for b in range(14):
    u,v=20*b,20*(b+1)
    while True:
        if (src/'remote.log').exists() and 'DONE 1' in (src/'progress.log').read_text(encoding='utf8'):raise RuntimeError('GPU job stopped')
        log=(src/'progress.log').read_text(encoding='utf8')
        progress=[int(q) for q in re.findall(r'done (\d+) 280 tokens',log)]
        if (progress and max(progress)>=v) or (src/'transfer.json').exists():break
        time.sleep(10)
    command=f"sed -n '{u+1},{v}p' {remote}"
    check=f"{command} | sha256sum; {command}"
    for attempt in range(5):
        try:
            body=ssh(check)
            head,content=body.split('\n',1)
            assert head.split()[0]==hashlib.sha256(content.encode()).hexdigest()
            docs=list(map(json.loads,content.splitlines()))
            assert len(docs)==20
            break
        except Exception as e:
            print('retry',b,str(e)[:80],flush=True)
            if attempt==4:raise
            time.sleep(20)
    for a,w in zip(docs,packet[u:v],strict=True):
        assert all(a[k]==w[k] for k in ('i','arm','id','prediction','prompt'))
        assert a['content']==t.decode(a['tokens'],skip_special_tokens=True)
        assert a['stopped']==(a['tokens'][-1] in [151643,151645]) and (a['stopped'] or len(a['tokens'])==192)
    if b==0:
        probe=rows(ROOT/'probe03_21647/result/responses.jsonl')
        for a in probe:
            if a['arm']=='retain': continue
            w=next(r for r in docs if r['id']==a['id'] and r['arm']==a['arm'])
            assert a['tokens']==w['tokens']
    blind=[];key=[]
    for i in range(u//2,v//2):
        r=frozen[i];arms=r['arms'];srcrows={a['arm']:a for a in docs if a['i']==i}
        srcrows['retain']=retain[i]
        index={}
        for k in ('old','new','retain'):
            m=srcrows[k]
            assert m['id']==r['id'] and m['prompt']==arms[k]['prompt']
            idx=(m['content'],tuple(records(arms[k])))
            index.setdefault(idx,[]).append(k)
        choices=list(index)
        perm=random.Random(i+231282);perm.shuffle(choices)
        stems=list(dict.fromkeys(h for text,hist in choices for h in hist))
        perm.shuffle(stems)
        cur=arms['old']['public'][1]['content'].split('学情记录\n')[0]
        replies=[]
        for j,(text,hist) in enumerate(choices):
            label=str(i+1)+chr(97+j)
            replies.append(dict(label=label,content=text,positions=sorted(stems.index(h)+1 for h in hist)))
            key.append(dict(i=i+1,label=label,arms=index[(text,hist)]))
        blind.append(dict(i=i+1,current=cur,stems=stems,replies=replies))
    (out/f'block{b:02}.jsonl').write_text(content,encoding='utf8',newline='')
    save(out/f'blind{b:02}.jsonl',blind);save(out/f'key{b:02}.jsonl',key)
    dump(out/f'ready{b:02}.json',dict(sha=head.split()[0],indices=[u,v],n=len(key),time=time.time()))
    print('checked',v,'responses',len(key),'reviews',flush=True)
dump(out/'status.json',dict(finished=True,n=280))
