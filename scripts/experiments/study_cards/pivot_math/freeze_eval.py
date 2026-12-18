"""Freeze formal outputs, exact archived matches and unsent jobs. No network or secrets."""
from ..time_binding.pack import *
from ..math_weight.pack import verify
from .panel import BASE
ARMS=['vocab','binary']
from collections import Counter
from ..evidence_gate import freeze_eval as old

def archive():
    known,anchor,base,protocol=old.archive()
    root=old.BASE
    manifest=load(root/'model_queue01/manifest.json')
    assert manifest['builder']==sha(Path(old.__file__)) and protocol==manifest['protocol']
    jobs,links,p=old.plan(manifest['stage'],manifest['audit'])
    assert p==protocol and len(jobs)==273 and jobs==read(root/'model_queue01/jobs.jsonl')
    assert links==read(root/'model_queue01/links.jsonl')
    info=load(root/'model_stats01/recheck.json')
    assert info['parser']==dict(confirmed=269,empty_2500=3,transport=1)
    ev=root/'model_evaluation';settings=load(ev/'config.json')
    assert settings['queue']==sha(root/'model_queue01/manifest.json') and settings['protocol']==protocol
    assert settings['script']==sha(Path(old.__file__).with_name('grade.py'))
    calls={t['slot']:t for t in read(ev/'calls.jsonl')}
    grades={t['slot']:t for t in read(ev/'scores.jsonl')}
    assert len(calls)==273 and len(grades)==269
    paired={r['id']:r for r in read(root/'model_stats01/paired.jsonl')}
    for i,t in enumerate(jobs,1):
        r=calls[i]
        assert (r['id'],r['arm'])==(t['id'],t['arm'])
        key=t['id'],t['content']
        assert key not in known
        score=None
        if i in grades:
            assert r['status']==200 and r['model']==protocol['judge']
            assert all(grades[i][k]==t[k] for k in ['id','arm'])
            score=grades[i]['content_scores']
        else:assert 'transport' in r or (r['status']==200 and r['model']==protocol['judge'])
        assert score==paired[t['id']]['scores'][t['arm']]
        known[key]=('evidence_gate/'+t['arm'],score)
    return known,anchor,base,protocol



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
