"""All three saved training-pool trajectories. The held-out students never enter this experiment."""
from ..tutor_reflect.train_panel import records,Tokenizer,TOK,locked,START
from ..tutor_repair.task import *
import sys
HERE=Path(__file__).parent
BASE=Path('outputs/pa_opsd/tutor_reflect_20261217_r1')
ARMS=('generic','skill')
def common(x,y):
    return next((j for j,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
def inputs():
    tok=Tokenizer.from_file(str(TOK));d=BASE/'fit05/result'
    assert digest(d/'trace.jsonl')==read(d/'done.json')['sha']['trace.jsonl']
    assert digest(BASE/'fit01/result/fit.jsonl')==read(BASE/'fit01/result/done.json')['sha']['fit.jsonl']
    raw=rows(BASE/'fit01/result/fit.jsonl');ts=records(BASE)
    assert ts==rows(BASE/'fit05_in/train.jsonl')
    tr={(x['i'],x['tag']):x for x in rows(d/'trace.jsonl')}
    assert len(tr)==48
    for j,(t,r) in enumerate(zip(ts,raw,strict=True)):
        assert r['id']==t['id'] and r['prompt']==t['prompt']
        texts=dict(plain=r['content'])
        paths=dict(plain=r['tokens'])
        advice={};prompts={'plain':t['public']};encoded={'plain':t['prompt']}
        for k in ARMS:
            x=tr[t['i'],k]
            assert t['id']==x['id'] and x['step']==j//2
            texts[k]=x['text'];paths[k]=x['roll']
            assert tok.decode(paths[k],skip_special_tokens=True)==texts[k]
            teacher=t['teacher'][k]
            assert teacher[2]['content']==texts['plain'] and teacher[:2]==t['public']
            prompts[k]=teacher;encoded[k]=t['private'][k]
            y=teacher[-1]['content'].split('\n',1)[1]
            advice[k]=tok.encode(y,add_special_tokens=False).ids+[151645]
            assert tok.decode(advice[k],skip_special_tokens=True)==y
        copy=locked.messages(t,texts['plain'],texts['plain'],tok)
        prompts['copy']=copy['public'];encoded['copy']=copy['prompt']
        assert all(len(x)+192<=4096 for x in encoded.values())
        yield dict(i=t['i'],id=t['id'],step=j//2,paths=paths,prompts=prompts,encoded=encoded,advice=advice,
            prior={k:{a:tr[t['i'],k][a] for a in ['loss','match','grad']} for k in ARMS})
def panel(o):
    group=list(inputs());assert len(group)==24
    o.mkdir()
    for t in group:add(o/'train.jsonl',t)
    write(o/'manifest.json',dict(stage=o.name.removesuffix('_in'),code={'worker.py':digest(HERE/'worker.py')},
        plan=digest(o.parent/'方案.md'),parent=digest(START),seed=1216,lr=0,api=0,steps=0,
        files={'train.jsonl':digest(o/'train.jsonl')},source=digest(BASE/'fit05/result/trace.jsonl')))
if __name__=='__main__':panel(Path(sys.argv[1]))
