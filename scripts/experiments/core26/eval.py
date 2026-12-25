"""Offline index of verified BUPT scores and exact duplicate requests. No service initialization."""
from . import *
from .plan import verify,SPECS,DATA
from ..opd_evolution_research import content_deck as deck
from ..opd_evolution_research.adaptive.policy import KEYS
from ..dk_teacher128 import grade as engine
from ..tutor_loss20.grade import arrange,replay,CFG
from ..grounded42.judge import cache as archived
import sys,os,statistics,collections

def origin(x):
    # A few preserved archives are junctions. Keep their literal local path for read-only checks.
    p=Path(x).absolute()
    return (p.relative_to(Path.cwd()) if p.is_relative_to(Path.cwd()) else p).as_posix()

def new_cache(sc,refs):
    # The complete pinned baseline is already linked to its audited scores.
    history,_=archived(sc,refs,[])
    db=collections.defaultdict(list)
    for file in sorted(R.parent.glob('*/content/config.json')):
        data=read(file)
        if file.parent.parent==R or any(data.get(k)!=v for k,v in CFG.items()):continue
        for f in sorted(file.parent.glob('*.jsonl')):
            values=rows(f)
            if not values or not {'id','key','slot','pred','gold'}<=set(values[0]):continue
            assert len(values)==140
            for v in values:db[v['id'],v['key']].append((f,v))
    # Supplemental SFT420 scores were filed separately from content/ by correction22.
    old=R.parent/'correction22_20261220_r1'
    folder=old/'starting'
    schedule=read(folder/'schedule.json');fn=old/'startscore01/sft.jsonl'
    assert all(read(folder/'config.json')[k]==v for k,v in CFG.items())
    assert sha(fn)==schedule['jobs'] and schedule['first']==sha(R.parent/'tutor_transfer20_20261220_r1/initial01/result/responses.jsonl')
    for v in rows(fn):
        db[v['id'],v['key']].append((folder/'schedule.json',v))
    # M2u lives in a separate concurrent IC project. Its 1–5 IC calls are
    # deliberately ineligible. Only the pinned four-dimension jobs can match.
    for cfg in sorted(R.parent.glob('ic_*/prep*/official/config.json')):
        folder=cfg.parent.parent
        if any(read(cfg).get(k)!=v for k,v in CFG.items()):continue
        meta=read(folder/'config.json');fn=folder/'extra.jsonl'
        assert sha(fn)==meta['files']['extra.jsonl'] and meta['upstream']==deck.UPSTREAM
        assert meta['endpoint']==deck.GATEWAY and meta['model']==deck.MODEL
        gold={r['_key']:sc._norm_text(r['content']) for r in refs}
        extra=rows(fn)
        assert len(extra)==meta['additional_content']
        assert len({x['id'] for x in extra})==len(extra)
        for x in extra:
            assert x['gold']==gold[x['id']] and deck.bind(sc,x['pred'],x['gold'])==x['key']
            db[x['id'],x['key']].append((cfg,x))
    from .prior import candidates
    candidates(sc,refs,db)
    return history,db

def index(tag):
    verify();hidden()
    dest=R/tag;dest.mkdir()
    sc,refs=deck.source();ids={r['_key'] for r in refs}
    conditions=dict(judge=deck.MODEL,endpoint=deck.GATEWAY,gold=deck.REFERENCE,scorer=deck.GRADER,
        upstream=deck.UPSTREAM,temperature=0,max_tokens=2500,thinking='disabled')
    used=[];skip=[];seen=set();records=[]
    for p in sorted(list(R.parent.glob('*/*/evaluation/config.json'))+list(R.parent.glob('*/*/*/evaluation/config.json'))):
        cfg=read(p)
        if any(cfg.get(k)!=v for k,v in conditions.items()):continue
        if set(cfg.get('ids',[]))!=ids or len(cfg['ids'])!=140 or not (p.parent/'scores.jsonl').exists():continue
        scores=p.parent/'scores.jsonl'
        results=rows(scores)
        if not results or 'content_scores' not in results[0]:continue
        for k,name in sorted(cfg['paths'].items()):
            h=cfg['sha256'][k]
            if h in seen:continue
            f=Path(name)
            if not f.is_file() or sha(f)!=h:
                skip.append([origin(p),k,'missing or stale']);continue
            v=rows(f);z=[e for e in results if e['arm']==k]
            if len(v)!=140 or {u['id'] for u in v}!=ids or not z or len({u['id'] for u in z})!=len(z) or not {u['id'] for u in z}<=ids:
                skip.append([origin(p),k,'unbound']);continue
            z={u['id']:u['content_scores'] for u in z if u.get('content_scores') and set(u['content_scores'])==set(KEYS)}
            if not z:continue
            meta=dict(config=origin(p),config_hash=sha(p),source=origin(scores),sha=sha(scores),text=origin(f),text_hash=h,arm=k)
            for x in v:
                if x['id'] not in z:continue
                records.append(dict(index=len(used),id=x['id'],pred=sc._norm_text(x['content']),scores=z[x['id']]))
            meta['usable']=len(z)
            used.append(meta)
            if len(z)==140:seen.add(h)
    lines(dest/'records.jsonl',records)
    dump(dest/'verified.json',dict(used=used,excluded=skip,n=len(records),api=0,
        config=conditions,hash=sha(dest/'records.jsonl'),plan=sha(R/'plan.json')))
    print(len(used),len(records),len(skip),flush=True)

def lookup(sc,refs,groups):
    prior,db=new_cache(sc,refs)
    dest=R/'index03'
    v=read(dest/'verified.json')
    assert v['hash']==sha(dest/'records.jsonl') and v['plan']==sha(R/'plan.json')
    legacy=collections.defaultdict(list)
    for t in rows(dest/'records.jsonl'):legacy[t['id'],t['pred']].append(t)
    checked={}
    def confirm(fn,h):
        if fn not in checked:checked[fn]=sha(fn)
        assert checked[fn]==h
    proofs=[]
    for jobs in groups.values():
        for j in jobs:
            k=j['id'],j['key']
            if k in prior:continue
            for f,old in db.get(k,[]):
                assert j['pred']==old['pred'] and j['gold']==old['gold']
                rec=replay(sc,old,f.parent/'calls')
                if rec:
                    prior[k]=rec;break
            if k in prior:continue
            for old in legacy.get((j['id'],j['pred']),[]):
                w=v['used'][old['index']]
                for n,h in [('source','sha'),('config','config_hash'),('text','text_hash')]:confirm(w[n],w[h])
                assert all(read(w['config'])[n]==q for n,q in v['config'].items())
                assert deck.bind(sc,old['pred'],j['gold'])==j['key']
                prior[k]=dict(**w,scores=old['scores'],legacy_complete=w['usable']==140)
                break
    return prior

def read_jobs(names,directory):
    sc,refs=deck.source()
    by={}
    for name in names:
        job=R/name
        c=read(job/'verified.json')
        arm=c['arm'];assert arm in SPECS and arm not in by and not c['short'] and c['dev']==140
        assert c['plan']==sha(R/'plan.json') and rows(job/'payload/dev.jsonl')==rows(DATA/'dev.jsonl')
        # Early baseline receipts already bound the output inside artifacts.
        # Materialize a transport-only view for the older reader without modifying any receipt.
        from .execute import attest
        assert attest(job)==c
        if 'sha' not in c:
            import shutil
            assert arm in ('raw','b0')
            path=job/'result/responses.jsonl'
            tmp=directory/('bound_'+arm)
            (tmp/'result').mkdir(parents=True)
            shutil.copyfile(path,tmp/'result/responses.jsonl')
            assert sha(path)==c['artifacts']['responses.jsonl']==sha(tmp/'result/responses.jsonl')
            dump(tmp/'verified.json',dict(sha=sha(path),source=rel(path),receipt=sha(job/'verified.json')))
            job=tmp
        by[arm]=engine.bind(arm,sc,refs,job=job,directory=directory,loader=lambda:(None,rows(DATA/'dev.jsonl')))
    return sc,refs,by

def preview(tag,*names):
    verify();hidden()
    dest=R/tag;dest.mkdir()
    sc,refs,by=read_jobs(names,dest)
    prior=lookup(sc,refs,by)
    jobs,dup=arrange(by,prior)
    lines(dest/'requests.jsonl',jobs)
    dump(dest/'reuse.json',dup)
    total=sum(bool(x['key']) for x in jobs)
    counted={k:sum(j['slot'] in dup and 'scores' in dup[j['slot']] for j in js) for k,js in by.items()}
    reused=sum(counted.values())
    same=sum('repeat' in x for x in dup.values())
    assert total+same+reused+sum(not x['key'] for x in jobs)==140*len(names)
    out=dict(plan=sha(R/'plan.json'),runners=list(names),n=140*len(names),api=0,
        archived=counted,matched=reused,duplicates=same,blank=sum(not x['key'] for x in jobs),needed=total,
        config=CFG,manifest={f.relative_to(dest).as_posix():sha(f) for f in dest.rglob('*') if f.is_file()})
    dump(dest/'verified.json',out)
    print({k:v for k,v in out.items() if k not in ['manifest','config']},flush=True)
if __name__=='__main__':
    hidden()
    if sys.argv[1] in ['online','finish']:
        from . import grading
        {'online':grading.online,'finish':grading.finish}[sys.argv[1]](*sys.argv[2:])
    else:
        {'index':index,'preview':preview}[sys.argv[1]](*sys.argv[2:])
