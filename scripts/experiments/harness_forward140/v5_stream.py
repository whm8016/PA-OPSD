"""Fetch completed records without modifying remote jobs. Verify against final receipts."""
from .v5_run import R,V,PORTS,rows,read,save,dump,sha,gpu
from .v5_stage import BASE_RESP,records
from pathlib import Path
from transformers import AutoTokenizer
import sys,time,json,re,hashlib,random
out=Path(sys.argv[1]);pack=R/'pack01'
targets=rows(pack/'all.jsonl');raw=rows(BASE_RESP)
tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
assert sha(pack/'all.jsonl')==read(pack/'status.json')['hashes']['all.jsonl']
jobs={p:rows(pack/f'full{p}.jsonl') for p in PORTS}
used={p:[] for p in PORTS}
lookup={}
dump(out/'config.json',dict(code=sha(Path(__file__)),pack=sha(pack/'all.jsonl'),base=sha(BASE_RESP),series='full01',batch=10))
for i in range(10,141,10):
    for p in PORTS:
        dest=R/f'gpu_full01_{p}'
        need=sum(t['i']<=i for t in jobs[p]);start=len(used[p])
        if need<=start:continue
        while True:
            path=dest/'progress.log'
            text=path.read_text(encoding='utf8') if path.exists() else ''
            if (R/f'full01_{p}/exit.txt').exists() and not (R/f'full01_{p}/verified.json').exists():raise ValueError('Check '+str(p))
            if (dest/'transfer.json').exists() or max([0]+[int(t) for t in re.findall(r'done (\d+) \d+ tokens',text)])>=need:break
            time.sleep(8)
        name=f'opsd-bupt/runs/{R.name}/{dest.name}/result/responses.jsonl'
        cmd=f"sed -n '{start+1},{need}p' {name}"
        ssh,_=gpu.transit(p)
        for j in range(8):
            try:
                if (dest/'transfer.json').exists(): part=rows(dest/'result/responses.jsonl')[start:need]
                else:
                    pin,body=ssh(cmd+' | sha256sum; '+cmd).split('\n',1)
                    assert pin.split()[0]==hashlib.sha256(body.encode()).hexdigest()
                    part=list(map(json.loads,body.splitlines()))
                assert len(part)==need-start
                break
            except Exception as e:
                print('retry',p,i,type(e).__name__)
                if j==7:raise
                time.sleep(10)
        for x,y in zip(jobs[p][start:need],part,strict=True):
            assert all(x[k]==y[k] for k in ('i','arm','id','prediction','prompt'))
            assert y['content']==tok.decode(y['tokens'],skip_special_tokens=True)
            assert y['stopped']==(y['tokens'][-1] in [151643,151645]) and (y['stopped'] or len(y['tokens'])==192)
            if y['i']<=2:
                test=next(z for z in rows(R/f'gpu_probe01_{p}/result/responses.jsonl') if z['i']==y['i'] and z['arm']==y['arm'])
                assert y['tokens']==test['tokens']
            lookup[y['i'],y['arm']]=y
        used[p].extend(part)
    block=[];blind=[];key=[]
    for idx in range(i-9,i+1):
        lookup[idx,'full']=raw[idx-1]
        alts={}
        for t in targets[(idx-1)*3:idx*3]:
            y=lookup[idx,t['reuse'] or t['arm']]
            assert y['id']==t['id'] and y['prompt']==t['prompt']
            block.append(dict(**t,content=y['content'],tokens=y['tokens'],stopped=y['tokens'][-1] in [151643,151645]))
            if t['arm']=='full':continue
            alts.setdefault((y['content'],tuple(records(t))),[]).append(t['arm'])
        choices=list(alts);random.Random(419+idx).shuffle(choices)
        for k,(answer,events) in enumerate(choices):
            label=str(idx)+chr(97+k)
            blind.append(dict(label=label,current=t['public'][1]['content'].split('学情记录\n')[0],events=events,answer=answer))
            key.append(dict(label=label,i=idx,arms=alts[answer,events]))
    save(out/f'block{i}.jsonl',block);save(out/f'blind{i}.jsonl',blind);save(out/f'key{i}.jsonl',key)
    dump(out/f'ready{i}.json',dict(sha=sha(out/f'block{i}.jsonl'),blind=sha(out/f'blind{i}.jsonl'),n=len(blind)))
    print('completed',i,'students',len(blind),'distinct review items')
for p in PORTS:
    dest=R/f'full01_{p}'
    while not (dest/'exit.txt').exists():time.sleep(5)
    final=R/f'gpu_full01_{p}/result/responses.jsonl'
    assert sha(final)==read(dest/'verified.json')['hash'] and rows(final)==used[p]
dump(out/'status.json',dict(n=420,receipt=True,counts={p:len(used[p]) for p in PORTS}))
