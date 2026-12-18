"""Reconcile the anchored, queued and earlier Content receipt formats with zero calls."""
from .pack import *
from collections import Counter
from ..lesson_rank.evaluate import bind
from ..harness.cross_scores import vector

def attach(rows):
    pub=read(PACK/'public.jsonl')
    prior,ledger=bind(pub,load(PACK/'manifest.json'))
    protocol=ledger['protocol']
    info=load(BASE/'pack01/done.json')['models']
    assert protocol['ids']==[r['id'] for r in rows]
    for i,p in enumerate(FOLDERS):
        f=p/'generate/responses.jsonl'
        assert sha(f)==info[p.name]['text']
        for t,b in zip(rows,read(f),strict=True):
            assert b['content']==t['texts'][i] and t['id']==b['id']
    sources=[['uniform'] for _ in rows]
    cache=[[prior['uniform'].get(t['id'])] for t in rows]
    hashes=ledger['files']
    def grab(p):
        hashes[str(p)]=sha(p)
        return read(p) if p.suffix=='.jsonl' else load(p)
    for root,arms in [(CP,NAMES[1:3]),(CS,NAMES[3:5])]:
        q=root/'model_queue01';e=root/'model_evaluation'
        cfg=grab(e/'config.json')
        meta=grab(q/'manifest.json')
        assert cfg['protocol']==meta['protocol']==protocol and cfg['queue']==sha(q/'manifest.json')
        assert cfg['retries']==0
        jobs=grab(q/'jobs.jsonl')
        links=grab(q/'links.jsonl')
        paired=grab(root/'model_stats01/paired.jsonl')
        assert meta['jobs_hash']==sha(q/'jobs.jsonl') and meta['links_hash']==sha(q/'links.jsonl')
        assert all(meta['binding'][a]==info[a]['text'] for a in arms)
        calls=grab(e/'calls.jsonl');ok=grab(e/'scores.jsonl');bad=grab(e/'failures.jsonl')
        for seq in [calls,ok+bad]:
            assert sorted(r['slot'] for r in seq)==list(range(1,len(jobs)+1))
            for r in seq:
                job=jobs[r['slot']-1]
                assert (r['id'],r['arm'])==(job['id'],job['arm'])
                assert r.get('model',protocol['judge'])==protocol['judge']
        tasks={(r['id'],r['arm']):r['content'] for r in jobs}
        assert len(tasks)==len(jobs)
        values={(r['id'],r['arm']):r['content_scores'] for r in ok}
        for j,(r,link,z) in enumerate(zip(rows,links,paired,strict=True)):
            assert z['id']==link['id']==r['id'] and z['i']==link['i']==j+1 and z['qid']==r['qid']
            assert z['source']==link['source'] and z['scores']['uniform']==cache[j][0]
            for a in arms:
                i=NAMES.index(a)
                pointer=link['source'][a];key=(r['id'],a)
                if pointer==a:
                    assert tasks.pop(key)==r['texts'][i]
                    value=values.get(key)
                    source=a
                else:
                    k=NAMES.index(pointer.split('/')[-1])
                    assert k<i and r['texts'][i]==r['texts'][k] and key not in tasks
                    value=cache[j][k];source=sources[j][k]
                    assert link['prior'][pointer]==value
                assert z['scores'][pointer]==value
                cache[j].append(value);sources[j].append(source)
        assert not tasks
    for i in [5,6]:
        a=NAMES[i];e=FOLDERS[i]/'evaluation'
        cfg=grab(e/'config.json')
        assert all(cfg[k]==v for k,v in protocol.items()) and cfg['sha256'][a]==info[a]['text']
        scores=[r for r in grab(e/'scores.jsonl') if r['arm']==a]
        calls=grab(e/'calls.jsonl')
        failed=grab(e/'failures.jsonl') if (e/'failures.jsonl').exists() else []
        assert all(r['model']==protocol['judge'] and r['arm']==a for r in calls)
        assert len(set(t['slot'] for t in calls))==len(calls)
        nc=Counter(r['id'] for r in calls);nf=Counter(r['id'] for r in failed)
        assert nc==Counter(r['id'] for r in scores if 'reused_from' not in r)+nf
        by={r['id']:r for r in scores}
        assert len(by)==len(scores)==140
        for j,r in enumerate(rows):
            hit=by[r['id']]
            if 'reused_from' in hit:
                f=Path(hit['reused_from'])
                assert f.parent.parent.name=='sft314'
                raw=read(f)[j]
                assert raw['id']==r['id'] and raw['content']==r['texts'][i]==pub[j]['texts'][3]
                assert hit['content_scores']==prior['sft314'][r['id']]
            cache[j].append(hit['content_scores']);sources[j].append(a)
    bound=[]
    for r,values,source in zip(rows,cache,sources,strict=True):
        assert len(values)==len(source)==7
        for i,v in enumerate(values):
            assert v==values[NAMES.index(source[i])]
            if v is not None:vector(v)
        bound.append(dict(j=r['j'],qid=r['qid'],id=r['id'],sources=source,scores=values))
    return bound,dict(hashes=hashes,protocol=protocol,n=[sum(r['scores'][i] is not None for r in bound) for i in range(7)],api=0)
