"""Recheck selected rerun weights and reuse only exact same-student, same-text judgments."""
from .verify import *
from .report import campus,judge,labels,explicit
from .rerun import selected
from ..tutor_admit.dk import main
from ..tutor_admit.progress import ledger

def check(b):
    fit=rows(b/'panel01/fit.jsonl')
    t=selected(fit,b/'fit01',1,[314])
    raw=read(b/'补充复核.json')
    assert raw['raw']==digest(b/'correct02/new2.jsonl') and raw['labels']==digest(b/'correct02/review2.json')
    parent=flatten(b/'fit01/live1/adapter_model.safetensors')
    tok=Tokenizer.from_file(str(TOK))
    for r in [2,3]:
        d=b/f'correct0{r}'
        if r==3:t=selected(t,b/'correct02',2,[int(i) for i in raw['veto']])
        assert rows(d/'used.jsonl')==t and read(d/'batch.json')['plan']==digest(b/'混合错误补充.md')
        fin=read(d/'done.json')
        assert fin['frozen'] and all(digest(d/k)==h for k,h in fin['sha'].items())
        step=read(d/'step.json')
        f=d/f'live{r}/adapter_model.safetensors'
        assert digest(f)==step['checkpoint'] and step['parent']==sha(parent)
        new=flatten(f)
        assert sha(new)==step['result'] and abs(np.linalg.norm((new-parent).astype(np.float64))-.02)<1e-6
        info=step['info']
        assert info['weights']==rank_weights(t,info['cos'])[0]
        logs=rows(d/'tokens.jsonl')
        assert len(logs)==16
        for j,u in enumerate(t):
            for z,k in enumerate(['chosen','rejected']):
                item=logs[2*j+z]
                _,cut,y=suffix(u,k)
                assert item['i']==u['i'] and item['labels']==y and item['cut']==cut
                assert min(item['first'],item['last'])>0 and item['scale']*(-1)**z<0
                assert tok.decode(u[k],skip_special_tokens=True)==u['texts'][z]
        if r==2:
            for a,v in zip(t,rows(d/'new2.jsonl'),strict=True):check_raw(a,v,tok)
        parent=new

def run(o,orig):
    b=o.parent;check(b)
    ts=rows(b/'panel01/eval.jsonl');tok=Tokenizer.from_file(str(TOK))
    assert read(b/orig/'summary.json')['sha']==digest(b/orig/'all.jsonl')
    prior=rows(b/orig/'all.jsonl')
    index={(v['i'],v['text']):v for v in prior}
    o.mkdir();known={};users={};todo=[]
    for t,v in zip(ts,rows(b/'correct03/corrected.jsonl'),strict=True):
        check_raw(t,v,tok);i=t['i']
        users[i]=t
        x=index.get((i,v['content']))
        if x is not None:
            known[i]=dict(x,name='corrected',reuse=x['name'])
        else:todo.append(v)
    random.Random(1217).shuffle(todo)
    for j,v in enumerate(todo,1):
        t=users[v['i']]
        h=hashlib.sha256((v['id']+'|'+v['content']).encode()).hexdigest()
        add(o/'blind.jsonl',dict(i=v['i'],j=j,key=h,q=facts(t)[0],text=v['content']))
        add(o/'links.jsonl',dict(key=h,j=j,i=v['i'],name='corrected',n=len(v['tokens']),limit=len(v['tokens'])==192,outside=v['outside']))
        add(o/'people.jsonl',t)
    if todo:
        write(o/'passed.json',dict(passed=True,n=len(todo),unique=len(todo),blind=digest(o/'blind.jsonl'),links=digest(o/'links.jsonl'),people=digest(o/'people.jsonl')))
        campus(lambda:judge(b/'extra_dk01',o.name))
        by=labels(b/'extra_raw01',o.name,'extra_dk01')
        for (i,k),v in by.items():
            v['explicit']=bool(explicit(users[i],v['text']))
            v['checked']=bool(v['ok'] and v['explicit'])
            v['linked']=bool(v['use'] and v['checked'])
            v['risk']=v['history'] or v['assume']
            known[i]=dict(v,reuse=None)
    assert set(users)==set(known)
    for i in users:add(o/'all.jsonl',known[i])
    metrics=read(b/orig/'summary.json')['table']['live']
    score={k:sum(v[k] for v in known.values()) for k in metrics}
    write(o/'result.json',dict(reused=len(known)-len(todo),new=len(todo),score=score,sha=digest(o/'all.jsonl')))
    ledger(b/'usage02')
    print(score)
if __name__=='__main__':main(run)
