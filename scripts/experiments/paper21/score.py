"""Same LongTutor grader and replay. Single writer, counting actual BUPT requests across stages."""
import sys
from pathlib import Path
from . import R,P,DK,PRIOR,read,rows,dump,lines,sha,hidden,fit_job
from ..tutor_loss20 import grade as old
from ..dk_teacher128 import grade as engine
from ..opd_evolution_research import content_deck as deck
from ..tutor_loss20.grade import replay,arrange,write_once,CFG
ROOT=R/'content'
C=ROOT/'calls'
CAP=1472
RETRY=72
def config():
    plan=read(R/'plan.json')
    assert plan['judge_cap']==CAP and CAP+plan['expert_cap']==plan['escalation']==1600
    assert deck.UPSTREAM=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    assert deck.MODEL=='deepseek-v4-flash' and deck.GATEWAY.rstrip('/')=='https://myai.bupt.edu.cn/llm-gw/v1'
    assert read(old.OLD/'config.json')==old.OLD_CFG
    assert all(read(old.ROOT/'config.json')[k]==v for k,v in CFG.items())
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'config.json').exists():assert read(ROOT/'config.json')==dict(**CFG,authorized=CAP,extra_cap=RETRY)
def tasks(arm,sc,refs):
    job=fit_job(arm)
    ck=read(job/'verified.json')
    assert ck['key']==arm and ck['n']==140 and ck['steps']==32 and ck['deterministic']
    assert ck['sha']==sha(job/'result/responses.jsonl')
    assert sha(job/'payload/dev.jsonl')==sha(P/'dev.jsonl')
    base=rows(DK/'demo01/result/responses.jsonl')
    assert all((x['prompt'],x['prediction'],x['id'])==(y['prompt'],y['prediction'],y['id']) for x,y in zip(rows(job/'result/responses.jsonl'),base,strict=True))
    return engine.bind(arm,sc,refs,job=job,directory=ROOT)
def cache(sc,refs):
    archive=old.cache(sc,refs)
    for arm in old.ARMS:
        ls=engine.bind(arm,sc,refs,job=PRIOR/(arm+'_fit01'),directory=old.ROOT)
        recorded=rows(PRIOR/'grades01'/(arm+'.jsonl'))
        for j,rec in zip(ls,recorded,strict=True):
            assert (j['id'],j['key'])==(rec['id'],rec['key'])
            if (j['id'],j['key']) in archive:continue
            v=replay(sc,j,old.C)
            if v:
                assert v['scores']==rec['scores']
                archive[(j['id'],j['key'])]=v
    return archive
def stage(tag,arms,score):
    if score and (ROOT/'paused.json').exists():
        raise RuntimeError('Scoring paused. Review the local comparison and remaining shared budget first.')
    config()
    dest=R/tag
    dest.mkdir()
    assert arms and len(set(arms))==len(arms) and tag.isalnum() and all(arm.replace('_','').isalnum() for arm in arms)
    sc,refs=deck.source()
    before=engine.budget(C)
    archive=cache(sc,refs)
    for src in sorted(ROOT.glob('*.jsonl')):
        a=src.stem
        if a in arms:continue
        for j in tasks(a,sc,refs):
            if (j['id'],j['key']) in archive:continue
            v=replay(sc,j,C)
            if v:archive[(j['id'],j['key'])]=v
    by={a:tasks(a,sc,refs) for a in arms}
    jobs,dups=arrange(by,archive)
    schedule=dict(arms=arms,seed=42,ordered=[j['slot'] for j in jobs],reuse=dups,before=before,cap=CAP,max_retry=RETRY,upstream=CFG)
    dump(dest/'schedule.json',schedule)
    print('jobs',len(jobs),'cached',len(dups),'before',before,flush=True)
    if not score:return
    left=sum(j['key'] is not None and engine.last(j,C).get('scores') is None for j in jobs)
    assert left+before[0]<=CAP
    def batches(sc,refs):
        assert all(tasks(a,sc,refs)==by[a] for a in arms)
        yield tag,jobs
    engine.execute(ROOT,CAP,RETRY,batches)
    alljobs={j['slot']:j for ls in by.values() for j in ls}
    result={}
    for arm,ls in by.items():
        rec=[]
        for j in ls:
            match=dups.get(j['slot'])
            if match and 'source' in match:
                assert sha(Path(match['source']))==match['sha']
                source=match
            else:
                r=alljobs[match['repeat']] if match else j
                assert (r['id'],r['key'])==(j['id'],j['key'])
                source=replay(sc,r,C)
            rec.append(dict(id=j['id'],index=len(rec),key=j['key'],slot=j['slot'],record=source,reused=bool(match),scores=source['scores'] if source else None))
        lines(dest/(arm+'.jsonl'),rec)
        result[arm]=dict(n=len(rec),valid=sum(x['scores'] is not None for x in rec),reused=sum(x['reused'] for x in rec),sha=sha(dest/(arm+'.jsonl')))
    budget,extra=engine.budget(C)
    assert budget<=CAP and extra<=RETRY
    assert sorted(read(f)['seq'] for f in C.glob('*.claim'))==list(range(1,budget+1))
    usage=[read(f)['usage'] for f in C.glob('*.json')]
    report=dict(config=CFG,calls=budget,new_calls=budget-before[0],retries=extra,raw=len(usage),errors=len(list(C.glob('*.error'))),
      usage={k:sum(u[k] for u in usage) for k in ('prompt_tokens','completion_tokens','total_tokens')},results=result)
    dump(dest/'verified.json',report)
    print(report)
if __name__=='__main__':
    hidden()
    mode,tag,*arms=sys.argv[1:]
    if mode=='validate':
        config()
        d=R/tag;d.mkdir()
        a=cache(*deck.source())
        dump(d/'verified.json',dict(previous=len(a),config=CFG,api=0))
        print(len(a))
    else:
        assert mode in ('score','dry')
        stage(tag,arms,mode=='score')
