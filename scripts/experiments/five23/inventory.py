"""Offline request inventory. Only replay original, successfully parsed, matching responses."""
from . import *
from ..dk_teacher128 import grade as engine
from ..opd_evolution_research import content_deck as deck
from ..tutor_loss20.grade import arrange,replay,CFG
from ..tutor_loss20 import R as OLD
from ..dk_teacher128 import R as DK
import sys

def build(scorer,refs,d,name):
    f=R/(name+'_fit01')
    data=rows(f/'result/responses.jsonl')
    assert sha(f/'result/responses.jsonl')==read(f/'verified.json')['text_sha']
    same=rows(A/'first_fit01/result/responses.jsonl')
    assert len(data)==len(same)==len(refs)==140
    jobs=[]
    for i,(x,y,g) in enumerate(zip(data,same,refs,strict=True)):
        assert all(x[k]==y[k] for k in ('id','prediction','prompt')) and x['id']==g['_key']
        a=scorer._norm_text(x['content'])
        b=scorer._norm_text(g['content'])
        jobs.append(dict(id=x['id'],slot=f'{name}_{i:03}',arm=name,pred=a,gold=b,key=deck.bind(scorer,a,b)))
    if not (d/(name+'.jsonl')).exists():lines(d/(name+'.jsonl'),jobs)
    assert rows(d/(name+'.jsonl'))==jobs
    return jobs

def inventory(d,names):
    assert deck.UPSTREAM=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    assert deck.MODEL=='deepseek-v4-flash' and deck.GATEWAY.rstrip('/')=='https://myai.bupt.edu.cn/llm-gw/v1'
    sc,refs=deck.source()
    jobs={a:build(sc,refs,d,a) for a in names}
    wanted={(x['id'],x['key']) for tasks in jobs.values() for x in tasks}
    found={}
    for src in (DK/'content',OLD/'content',A/'content',B/'content',B/'starting',G/'content'):
        if not (src/'config.json').exists():continue
        cfg=read(src/'config.json')
        if not all(cfg.get(k)==v for k,v in CFG.items()):continue
        for path in src.glob('*.jsonl'):
            if path.stat().st_size>5000000:continue
            for j in rows(path):
                k=(j.get('id'),j.get('key'))
                if k not in wanted or k in found or 'pred' not in j:continue
                v=replay(sc,j,src/'calls')
                if v:found[k]=v
    todo,dups=arrange(jobs,found)
    return jobs,todo,dups

if __name__=='__main__':
    d=R/sys.argv[1]
    d.mkdir()
    jobs,todo,dups=inventory(d,sys.argv[2:])
    info=dict(api=0,config=CFG,groups=list(jobs),existing=len(dups),api_needed=sum(bool(x['key']) for x in todo),empty=sum(not x['key'] for x in todo),ordered=[x['slot'] for x in todo],reuse=dups)
    dump(d/'schedule.json',info)
    print({k:v for k,v in info.items() if k not in ('ordered','reuse','config')})
