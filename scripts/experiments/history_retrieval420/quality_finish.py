"""Account for all attempts. Keep original scores, retry only missing panels."""
from .quality_grade import service,campus_connection,PROMPT
from .quality_select import Q
from .live_gpu import rows,dump,sha,read
from .quality_report import compare
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,sys,json,ctypes,threading
from collections import Counter

def run(out):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    old=Q/'blind02'
    cfg=read(old/'config.json')
    jobs=rows(Q/'select01/blind.jsonl')
    assert cfg['blind']==sha(Q/'select01/blind.jsonl') and cfg['prompt']==PROMPT and len(jobs)==140
    dump(out/'config.json',dict(cfg,cap=180,scope='blind01+blind02+blind03',source=sha(Path(__file__)),retry_max_tokens=4096))
    dirs=[Q/'blind01',old,out]
    (out/'calls').mkdir()
    def count():return sum(len(list((p/'calls').glob('*.claim'))) for p in dirs)
    for _ in range(360):
        if (old/'status.json').exists():break
        time.sleep(10)
    else:raise RuntimeError('Awaiting blind02 completion')
    left=[]
    for job in jobs:
        f=old/("%03d.json"%job['i'])
        if f.exists():
            z=read(f);assert sorted(z['scores'])==sorted(job['choices'])
            dump(out/f.name,z)
        else:left.append(job)
    dump(out/'retry.json',dict(initial=count(),missing=[x['i'] for x in left]))
    if left:
        api,g=service()
        lock=threading.Lock()
        def fill(job):
            with lock:
                n=count()
                if n>=180:return
                tag='%03d_r'%job['i'];f=out/'calls'/tag
                dump(f.with_suffix('.claim'),dict(seq=n+1,start=time.time(),i=job['i']))
            try:
                resp=api.chat.completions.create(model=g.model,temperature=0,max_tokens=4096,timeout=300,
                 messages=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(dict(question=job['question'],choices=job['choices']),ensure_ascii=False))],extra_body={'thinking':{'type':'disabled'}})
                dump(f.with_suffix('.json'),resp.model_dump(mode='json'))
                assert resp.model==g.model
                reply=resp.choices[0].message.content.strip().removeprefix(chr(96)*3+'json').strip(chr(96)).strip()
                d=json.loads(reply)
                d={k:([v,'未返回理由'] if type(v)==int else v) for k,v in d.items()}
                assert set(d)==set(job['choices']) and all(type(v)==list and len(v)==2 and type(v[0])==int and v[0] in range(-1,4) and type(v[1])==str and v[1] for v in d.values())
                dump(out/('%03d.json'%job['i']),dict(i=job['i'],slot=tag,scores=d))
                print('filled',job['i'],flush=True)
            except Exception as e:dump(f.with_suffix('.err'),dict(type=type(e).__name__))
        with campus_connection(), ThreadPoolExecutor(8) as pool:list(pool.map(fill,left))
    usage=Counter()
    for p in dirs:
        for f in (p/'calls').glob('*.json'):
            usage.update({k:v for k,v in (read(f).get('usage') or {}).items() if type(v)==int})
    done=dict(usage=usage,calls=count(),n=140,valid=len(list(out.glob('???.json'))))
    report=out/'compare';report.mkdir()
    compare(report,out.name)
    dump(report/'summary.json',dict(read(report/'summary.json'),**done))
    dump(out/'status.json',done)
if __name__=='__main__':run(Path(sys.argv[1]))
