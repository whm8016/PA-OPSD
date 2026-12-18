"""Complementary difference-only review. Never writes to the upstream experiment."""
import random
from .freeze import *
from ..lesson_rank.pack import extract
from ...tutor_replay.joint_eval import paired

def panel():
    check(BASE/'audit01')
    meta=load(BASE/'audit01/summary.json')
    d=REV.parent/'formal'
    rec=load(d/'receipt.json')
    assert sha(d/'receipt.json')==meta['receipt']
    arms=['fixed','live']
    for k in arms:assert sha(d/(k+'.jsonl'))==rec['hashes'][k+'.jsonl']
    files={k:read(d/(k+'.jsonl')) for k in arms}
    indices={r['i'] for r in read(BASE/'stats02/two.jsonl')}
    assert len(indices)==86
    cases=[];lookup={}
    for i,z in enumerate(read(PACK/'public.jsonl'),1):
        if i not in indices:continue
        q=extract(z['public'])[0]
        question=z['public'][1]['content'].split('\n知识点:')[0].split('\n',2)[-1].replace('$$','')
        assert 'question_' not in question
        texts=[files[k][i-1]['content'] for k in arms]
        assert all(files[k][i-1]['id']==z['id'] for k in arms)
        cases.append(dict(i=i,q=q,idx=None if texts[0]==texts[1] else [lookup.setdefault((q,question,t),len(lookup)) for t in texts]))
    rows=[dict(label=j,q=q,question=s,text=t) for (q,s,t),j in lookup.items()]
    random.Random(1216).shuffle(rows)
    order={r.pop('label'):j for j,r in enumerate(rows)}
    for c in cases:
        if c['idx'] is not None:c['idx']=[order[i] for i in c['idx']]
    return cases,rows

def run(out,mode):
    out.mkdir()
    z,b=panel()
    if mode=='list':
        write(out/'view.jsonl',b)
        write(out/'hidden.jsonl',z)
        print(len(z),len(b),sum(r['idx'] is not None for r in z))
    else:
        assert mode=='score'
        meta=check(BASE/'blind02')
        assert meta['method']==sha(Path(__file__)) and meta['review']==sha(BASE/'回放差值约定.md')
        assert b==read(BASE/'blind02/view.jsonl') and z==read(BASE/'blind02/hidden.jsonl')
        tags=[t.split(maxsplit=1) for t in (BASE/'判读.txt').read_text('utf8').splitlines()]
        assert all(x in ['E','U','P','ED','PD','UD'] and reason for x,reason in tags) and len(tags)==len(b)
        write(out/'labels.jsonl',[dict(**row,tag=t,reason=s) for row,(t,s) in zip(b,tags,strict=True)])
        for c in z:
            c['tags']=['=','='] if c['idx'] is None else [tags[k][0] for k in c['idx']]
        write(out/'pairs.jsonl',z)
        stats={}
        for key,fn in [('E',lambda t:t[0]=='E'),('EU',lambda t:t[0] in 'EU'),('P_noD',lambda t:t=='P'),('D',lambda t:t.endswith('D'))]:
            v=[int(fn(r['tags'][1]))-int(fn(r['tags'][0])) for r in z]
            stats[key]=paired([r['q'] for r in z],v)
        save(out/'summary.json',stats)
        print(stats)
    lock(out,dict(method=sha(Path(__file__)),review=sha(BASE/'回放差值约定.md')))

if __name__=='__main__':run(BASE/sys.argv[2],sys.argv[1])
