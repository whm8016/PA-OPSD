"""Pre-identity math review and post-hoc veto; do not change DK labels."""
import sys
from .verify import Path,read,rows,write,digest,add,ARMS
def run(o):
    b=o.parent;d=b/'report01'
    assert digest(d/'all.jsonl')==read(d/'summary.json')['sha']
    l=read(b/'math01/lock.json')
    assert l['source']==digest(b/'blind01/blind.jsonl') and l['rule']==digest(b/'独立验算.md')
    assert digest(b/'math01/lock.json')=='f6384953d881e31d1f682b1843d105fb865ba79d8d2356abcbaadbd7c34f90d8'
    o.mkdir()
    out={}
    by={}
    for v in rows(d/'all.jsonl'):
        j=str(v['j']);f={k:l[k].get(j) for k in ('M','D','uncertain')}
        veto=bool(f['M'] or f['D'])
        info=dict(**v,review=f,veto=veto,ok_after=v['checked'] and not veto,link_after=v['linked'] and not veto)
        add(o/'all.jsonl',info)
        by[v['i'],v['name']]=info
    assert len(by)==72
    for k in ['parent',*ARMS]:
        vs=[v for v in by.values() if v['name']==k]
        assert len(vs)==12
        out[k]={field:[v['i'] for v in vs if v['review'][field]] for field in ['M','D','uncertain']}
        out[k].update(survive=sum(v['ok_after'] for v in vs),link=sum(v['link_after'] for v in vs),
                      misses=[v['i'] for v in vs if v['veto'] and v['checked']],
                      equal_live=sum(v['text']==by[v['i'],'live']['text'] for v in vs))
        print(k,out[k])
    write(o/'counts.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
