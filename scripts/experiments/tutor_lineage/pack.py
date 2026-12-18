"""Match opposite recorded outcomes of the identical earlier item for the same current item."""
from pathlib import Path
import sys,collections,itertools
from ..tutor_handoff.pack import PACK,G,rows,digest,load,dump,write
from ..tutor_repair.task import split,date,q,H,facts
from tokenizers import Tokenizer

def pairs(data):
    groups=collections.defaultdict(lambda:[[],[]])
    for t in data:
        cur,good,bad=facts(t)
        for h in good|bad:
            groups[cur,h][int(h in good)].append(t)
    pool=[]
    for (cur,h),(no,yes) in sorted(groups.items()):
        for a,b in itertools.product(no,yes):
            def stem(t):
                old=next(r for r in split(t)[1][H] if q(r)==h)
                return tuple(w.split('\n时间: ')[0] for w in [split(t)[0],old])
            assert stem(a)==stem(b) and a['id']!=b['id']
            pool.append(dict(current=cur,h=h,no=a['i'],yes=b['i']))
    return pool

def run(o):
    o.mkdir()
    m=load(PACK/'manifest.json')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    people=[];questions=[];stems=[];counts={}
    for k,name,f in [('train','train',G/'rollouts.jsonl'),('dev','public',G/'generate/responses.jsonl')]:
        src=PACK/(name+'.jsonl')
        assert digest(src)==m[k]
        if k=='train':assert digest(f)==m['sources']['uniform']['rollouts']
        prior={t['id']:t for t in rows(f)}
        ts=rows(src);assert len(ts)==len(prior)==(420 if k=='train' else 140)
        people.append({t['id'].split('||')[0] for t in ts})
        questions.append({facts(t)[0] for t in ts})
        stems.append({split(t)[0].split('知识点:')[0].split('\n',1)[1].strip() for t in ts})
        data=[]
        for i,t in enumerate(ts,1):
            pub=t['public']
            pred=split(t)[2].splitlines()[0]
            old=prior[t['id']]
            if k=='dev':assert pred==old['prediction'] and t['texts'][0]==old['content']
            ps=tok.encode(''.join('<|im_start|>'+z['role']+'\n'+z['content']+'<|im_end|>\n' for z in pub)+'<|im_start|>assistant\n',add_special_tokens=False).ids
            assert ps==old['prompt']
            data.append(dict(id=t['id'],i=i,public=pub,prompt=ps,prediction=pred))
        group=pairs(data)
        write(o/(k+'.jsonl'),data)
        write(o/(k+'_pairs.jsonl'),group)
        counts[k]=dict(n=len(data),pairs=len(group),students=len({a[z] for a in group for z in ('yes','no')}),items=len({a['current'] for a in group}))
    assert len(people[0]|people[1])==560 and not questions[0]&questions[1]
    assert not stems[0]&stems[1],stems[0]&stems[1]
    print(counts)
    dump(o/'manifest.json',dict(files={f.name:digest(f) for f in o.glob('*.jsonl')},source=digest(PACK/'manifest.json'),base=digest(G/'adapter/adapter_model.safetensors'),entry=digest(Path(__file__)),counts=counts))

if __name__=='__main__':run(Path(sys.argv[1]))
