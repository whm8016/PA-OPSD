"""Freeze formal outputs, exact archived matches and unsent jobs. No network or secrets."""
import runpy
from .pack import *
from ..dual_transfer import receipts as rc
ARMS=['equal','math']

def archive():
    previous=rc.CS/'plan_models.py'
    assert sha(previous)=='3844e4e7e3063e2c555fbe6b82e130203a6437cb80b1fa53e65e9215077de4af'
    planner=runpy.run_path(str(previous))
    known,anchor,base=planner['lookup']()
    raw=read(PREV/'pack01/all.jsonl')
    bound,meta=rc.attach(raw)
    assert planner['pr']==meta['protocol']
    for t,w in zip(raw,bound,strict=True):
        assert t['id']==w['id']
        for k,(v,score) in enumerate(zip(t['texts'],w['scores'],strict=True)):
            pair=(t['id'],v)
            if pair in known:continue
            known[pair]='transfer/'+w['sources'][k],score
    return known,anchor,base,meta['protocol']

def plan(stage,audit):
    assert stage.startswith('fit')
    o=BASE/stage/'result';receipt=load(BASE/audit/'verified.json')
    assert receipt['ok'] and receipt['stage']==stage and receipt['done']==sha(o/'done.json')
    assert verify(o)['entry']==sha(Path(__file__).with_name('learn.py'))
    known,anchor,base,protocol=archive()
    data=[read(o/(a+'_dev.jsonl')) for a in ARMS]
    jobs=[];links=[]
    for j,(sid,prior,*new) in enumerate(zip(protocol['ids'],anchor,*data,strict=True),1):
        keys={'uniform':'uniform'};scores={'uniform':base.get(sid)}
        for arm,y in zip(ARMS,new,strict=True):
            assert sid==prior['id']==y['id'] and all(prior[k]==y[k] for k in ('prompt','prediction'))
            pair=(sid,y['content'])
            if pair not in known:
                known[pair]=arm,None
                jobs.append(dict(id=sid,arm=arm,content=y['content']))
            source,value=known[pair]
            if source=='grounded_opd_bupt_20261215_r1/uniform':
                assert prior['content']==y['content'] and scores['uniform']==value
                source='uniform'
            keys[arm]=source
            if source not in ARMS:scores[source]=value
        links.append(dict(i=j,id=sid,source=keys,prior=scores))
    assert len(links)==140 and len(jobs)==len({(z['id'],z['content']) for z in jobs})
    return jobs,links,protocol

def run(out,stage,audit):
    out.mkdir()
    jobs,links,p=plan(stage,audit)
    write(out/'jobs.jsonl',jobs);write(out/'links.jsonl',links)
    status=Counter('joint' if t['source'][a]=='uniform' else
                   'new' if t['source'][a]==a else 'shared' if t['source'][a] in ARMS else
                   'archive' if t['prior'][t['source'][a]] is not None else 'old_failure' for t in links for a in ARMS)
    save(out/'manifest.json',dict(protocol=p,stage=stage,audit=audit,jobs=len(jobs),status=status,api=0,
        plan=sha(BASE/'预案.md'),builder=sha(Path(__file__)),binding={a:sha(BASE/stage/'result'/(a+'_dev.jsonl')) for a in ARMS},
        jobs_hash=sha(out/'jobs.jsonl'),links_hash=sha(out/'links.jsonl')))
    print(len(jobs),status)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='lookup':
        out=BASE/sys.argv[2];out.mkdir()
        d,a,b,p=archive()
        assert len(a)==len(p['ids'])==140 and len(b)==139
        save(out/'done.json',dict(n=len(d),valid=sum(v is not None for k,v in d.values()),api=0,protocol=p,entry=sha(Path(__file__))))
        print(len(d),len(a),len(b))
    else:run(BASE/sys.argv[1],*sys.argv[2:])
