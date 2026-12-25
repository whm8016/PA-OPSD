"""LongTutor Content only. Use unchanged official grading, preserve the full 140 and audit all job hashes."""
from .common import *
from ..history_retrieval420.live_gpu import transit
from ..dk_teacher128.grade import execute,last,budget,deck
from collections import Counter
from statistics import mean
import sys,time,ctypes
out=Path(sys.argv[1]);r=out.parent;job=r/'train01_formal'
dev=rows(r/'pack01/v4/dev.jsonl')
tok=rows(r/'pack01/v4/tokens.jsonl')[420:]
assert not ctypes.windll.kernel32.GetConsoleWindow() and len(dev)==len(tok)==140
plan=read(job/'config.json');port=plan['port']
assert sha(r/'pack01/v4/dev.jsonl')==plan['files']['dev.jsonl']
assert sha(r/'pack01/v4/runner.py')==plan['files']['runner.py']
assert sha(r/'pack01/v4/manifest.json')==plan['files']['manifest.json']
before=rows(BASELINE/'results.jsonl')
assert len(before)==len(dev)
dump(out/'source.json',dict(source=sha(Path(__file__)),manifest=sha(job/'config.json'),dev=sha(r/'pack01/v4/dev.jsonl'),
    scoring='official Content only',pin=read(r/'pack01/verified.json'),cap=155,ids=[z['id'] for z in dev]))
remote=f'opsd-bupt/runs/{r.name}/{job.name}'
ssh,_=transit(port)
def receive(start):
    checked=job/'checked.json'
    while True:
        if checked.exists():
            path=job/'result/generate/responses.jsonl'
            assert sha(path)==read(checked)['outputs']
            return rows(path)[start:]
        if (r/'queue01/exit.txt').exists(): raise RuntimeError('Training receipt unavailable')
        if '420 105' not in (job/'progress.log').read_text(encoding='utf8'):
            time.sleep(25);continue
        try:
            body=ssh(f'cd {remote} && if test -f result/generate/responses.jsonl; then head -n $(wc -l <result/generate/responses.jsonl) result/generate/responses.jsonl | tail -n +{start+1}; fi')
            batch=[json.loads(t) for t in body.splitlines()]
        except (RuntimeError,ValueError) as e:
            print('waiting for completed records',type(e).__name__,flush=True)
            time.sleep(30);continue
        if len(batch)>=10 or len(batch)+start==140:return batch
        time.sleep(25)
def batches(sc,refs):
    gold={t['_key']:t for t in refs}
    assert set(gold)=={z['id'] for z in dev}
    for k,v in read(BASELINE/'config.json').items():
        if k not in ('authorized','extra_cap'):assert read(out/'config.json')[k]==v
    work=[];seen={};i=0
    while i<140:
        vals=receive(i)
        todo=[]
        for x in vals:
            k=x['id'];assert k==dev[i]['id']==tok[i]['id']==before[i]['id']
            assert x['prompt']==tok[i]['prompt'] and x['prediction']==dev[i]['prediction'] and 0<len(x['tokens'])<=192
            pred=sc._norm_text(x['content']);target=sc._norm_text(gold[k]['content'])
            key=deck.bind(sc,pred,target)
            a=dict(id=k,pred=pred,gold=target,key=key,slot=f'v4_{i:03}')
            if key and key==before[i]['key'] and before[i]['result']['scores']:
                assert before[i]['result']['key']==key
                a.update(reuse=i)
            elif key and key in seen:a.update(copy=seen[key])
            else:
                if key:seen[key]=i
                todo.append(a)
            with (out/'partial.jsonl').open('a',encoding='utf8') as f:print(json.dumps(dict(job=a,raw=x),ensure_ascii=False),file=f)
            i+=1;work.append(a)
        if todo:yield 'final_'+str(i),todo
    save(out/'jobs.jsonl',work)
execute(out,155,15,batches)
while not (job/'checked.json').exists():
    if (r/'queue01/exit.txt').exists():raise RuntimeError('Training receipt unavailable')
    time.sleep(10)
record=rows(out/'partial.jsonl')
assert [q['raw'] for q in record]==rows(job/'result/generate/responses.jsonl')
result=[];c=out/'calls';used=Counter()
for row in record:
    item=row['job']
    if 'reuse' in item:score=before[item['reuse']]['result']
    elif 'copy' in item:score=result[item['copy']]['result']
    else:score=last(item,c)
    assert not score or score['key']==item['key']
    result.append(dict(**item,result=score))
for a in c.glob('*.json'):
    reply=read(a);assert reply['model']=='deepseek-v4-flash'
    used.update({k:v for k,v in (reply.get('usage') or {}).items() if type(v)==int})
save(out/'results.jsonl',result)
scores=[z['result']['scores'] for z in result if z['result'].get('scores')]
metrics=['history_score','strategy_score','coherence_score','comprehension_score']
s=sum(mean(x[k] for k in metrics) for x in scores)
dump(out/'verified.json',dict(sha=sha(out/'results.jsonl'),n=len(result),ok=len(scores),calls=budget(c),usage=used,
    reused=sum('reuse' in z or 'copy' in z for z in result),bounds=[(s+(140-len(scores))*a)/140 for a in (1,5)],
    means={k:mean(x[k] for x in scores) for k in metrics+['overall_score']} if scores else {}))
