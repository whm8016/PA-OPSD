"""Select deployment or validation inputs. GPU never gets held-out action labels."""
from collections import Counter
from itertools import product
from .coach import annotated,Tokenizer,render,TOKEN
from .experience import compile_tasks
from .io import sha,rows,read,write,use,lines
from . import DIR,ROOT

def sorted_tuple(x):
    return (x['q'],*sorted(x['qs'][1:],key=int))
def synthetic(data):
    combos={}
    for x in data:
        key=sorted_tuple(x)
        if key in combos:continue
        rev=key[1]!=x['qs'][1]
        combos[key]=dict(q=key[0],qs=list(key),text=[x['text'][0]]+x['text'][1:][::(-1 if rev else 1)],cluster=x['cluster'])
    for j,(key,x) in enumerate(sorted(combos.items())):
        for k,(a,b) in enumerate(product((0,1),repeat=2)):
            yield dict(x,correct=[a,b],i=j*4+k,group=j)
def run(out,source,mode,lesson=''):
    tok=Tokenizer.from_file(str(TOKEN))
    tasks=[];settings={}
    if mode=='validate':
        data=[x for x in annotated(source) if x['part']=='validate']
        note=read(use(lesson,'lessons.json'))
        assert note['source']==source and note['sha']==sha(DIR/'experience.py')
        priority=note['priority']
        for x in data:
            for rev in (0,1):tasks.extend(compile_tasks(tok,x,rev,priority,note['control']))
        settings['lesson']=lesson
        assert len(data)==26 and len(tasks)==52*(2+2*len(priority))
    else:
        data=[x for x in rows(use(source,'samples.jsonl')) if x['part'] in ('stage','dev')]
        assert len(data)==208 and all(x['u']>420 for x in data)
        if mode=='flip':
            data=list(synthetic(data));assert len(data)==600
            lines(out/'combos.jsonl',data)
        elif mode=='external':
            assert len({x['u'] for x in data})==131
        else:raise ValueError(mode)
        tasks=[render(tok,x,rev,'public') for x in data for rev in (False,True)]
        assert all('经过核对' not in str(e['chat']) and '错稿复核' not in str(e['chat']) for e in tasks)
    lines(out/'samples.jsonl',tasks)
    cfg=dict(mode=mode,source=source,sha=sha(use(source,'samples.jsonl')),prompt=sha(DIR/'coach.py'),n=len(tasks),
        examples=len(data),maxlen=max(len(x['ids']) for x in tasks),kinds=Counter(x['arm'] for x in tasks),
        tokenizer=sha(TOKEN),api=0,**settings)
    write(out/'checks.json',cfg)
    print(len(data),cfg['kinds'],cfg['maxlen'])
