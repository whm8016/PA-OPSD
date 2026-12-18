"""Retest time ordering and upstream exposure by text and original problem number."""
from ..tutor_transfer.exposure import PRE,rows,read,elements,hits,exposed,add,write,facts,split,H
from pathlib import Path
import sys
def run(out):
    out.mkdir();b=out.parent
    tr=rows(PRE/'panel01/train.jsonl')
    dev=rows(PRE/'panel01/dev.jsonl')
    conf=rows(b/'screen01/confirm.jsonl')
    panel=rows(b/'cycle01_in/train.jsonl')
    base={x['i'] for j in range(1,4) for x in read(PRE/f'fit01/result/live{j}_examples.json')}
    direct={x['i'] for j in range(1,4) for x in read(b/f'cycle0{j}_in/live.json')}
    upstream={x['i'] for x in panel}|base
    sub={r['i'] for r in rows(b.parent/'tutor_transfer_20261216_r1/score01/per_item.jsonl') if r['arm']=='parent' and r['panel']=='dev'}
    dev=[x for x in dev if x['i'] in sub]
    assert len(dev)==62 and len(conf)==18 and len(direct)==12
    def students(ts):return {x['id'].split('||')[0] for x in ts}
    assert not students(tr)&students(dev)
    assert not students(conf)&students([x for x in tr if x['i'] in upstream])
    assert all(x==next(u for u in tr if u['i']==x['i']) for x in conf)
    stats={}
    for k,ids in [('current',direct),('earlier',base),('combined',upstream)]:
        seen=exposed([s for t in tr if t['i'] in ids for s in elements(t)])
        for name,group in [('confirm',conf),('dev',dev)]:
            same=[x['i'] for x in group if hits(elements(x)[0],seen)]
            other=[x['i'] for x in group if any(hits(h,seen) for h in elements(x)[1:])]
            if name=='confirm':assert not same and not other
            if k=='current':assert not same
            stats[k+'_'+name]=dict(people=len(ids),same=same,other=other)
            print(k,name,len(ids),len(same),len(other))
    for name,g in [('train',panel),('dev',dev),('confirm',conf)]:
        for t in g:
            cur,good,bad=facts(t)
            add(out/'time.jsonl',dict(panel=name,i=t['i'],question=cur,prior=len(split(t)[1][H]),good=len(good),bad=len(bad)))
    write(out/'counts.json',stats)
if __name__=='__main__':run(Path(sys.argv[1]))
