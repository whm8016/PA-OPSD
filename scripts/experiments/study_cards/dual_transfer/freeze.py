"""Apply the exact previous policies without looking at any Content score or label."""
import math
from .pack import *
from ..dual_read import freeze as prev

POOLS={f'drop_{NAMES[k]}':[i for i in range(7) if i!=k] for k in range(1,7)}
MAIN=list(POOLS)
POOLS.update(all=list(range(7)),prefix=[0,1,2],swap=[0,3,4],order=[0,5,6])
RULES=(*prev.ORDER,'cal','parent')

def choose(src,pool,weights,reverse=False):
    # Resolve same-text sources before ranking and keep the parent whenever present.
    order=[0]+(pool[:0:-1] if reverse else pool[1:])
    seen={}
    for k in order:seen.setdefault(src['hashes'][k],k)
    keep=list(seen.values())
    if src['blind']:return dict(choice={k:0 for k in RULES},pool=[0],allowed=[0],canonical=keep)
    m,p,h=[[src[k][i] for i in keep] for k in ('math','ped','hashes')]
    refs=[src['flags'][i]['refs'] for i in keep]
    res=prev.select(refs,m,p,h)
    score=[a*weights[0]+b*weights[1]+math.log1p(len(src['texts'][i]))*weights[2] for i,a,b in zip(keep,m,p,strict=True)]
    choices=res['choices']|dict(cal=prev.top(score,res['allowed'],h,0),parent=0)
    out=dict(choice={k:keep[j] for k,j in choices.items()},pool=[keep[j] for j in res['pool']],
             allowed=[keep[j] for j in res['allowed']],canonical=keep)
    assert (out['choice']['on_ped']==0)==(out['choice']['dual']==0)
    for k,i in out['choice'].items():
        if k!='loose':assert src['flags'][i]['refs']==src['flags'][0]['refs']
    return out
def files():
    return {str(p):sha(p) for p in [BASE/'预案.md',Path(__file__),Path(prev.__file__),Path(__file__).with_name('pack.py'),
          Path(__file__).with_name('readout.py'),OLD/'fit01/done.json',OLD/'freeze01/done.json',
          BASE/'pack01/done.json',BASE/'math01/done.json',BASE/'ped02/done.json']}
def collect():
    src=BASE/'pack01'
    assert verify(src)['code']==sha(Path(__file__).with_name('pack.py'))
    assert verify(OLD/'freeze01')['files'][str(Path(prev.__file__))]==sha(Path(prev.__file__))
    verify(OLD/'fit01')
    weights=load(OLD/'fit01/results.json')['all']['model']['weight']
    rows=read(src/'all.jsonl')
    drafts=read(src/'drafts.jsonl')
    original=read(OLD/'freeze01/choices.jsonl')
    for kind in ['math','ped']:
        folder=BASE/('math01' if kind=='math' else 'ped02')
        info=verify(folder)
        cfg=load(folder/'config.json')
        assert cfg['key']==info['key'] and cfg['data']==sha(src/'done.json') and cfg['api']==cfg['updates']==0
        assert cfg['code']==sha(Path(__file__).with_name('readout.py'))
        assert cfg['key']==(load(PRIOR/'encode01/done.json')['lock'] if kind=='math' else load(OLD/'ped02/done.json')['signature'])
        by={}
        for z,b in zip(read(folder/'rows.jsonl'),drafts,strict=True):
            assert all(z[a]==b[a] for a in ('j','i','digest'))
            assert z['tokens'][-1]==198 and math.isfinite(z['value'])
            if kind=='math':assert z['idx'][-1]==len(z['tokens'])-1 and z['value']==z['logits'][-1]
            by[z['j'],z['digest']]=z['value']
        for r,old in zip(rows,original,strict=True):
            if r['blind']:continue
            assert old['h'][0]==r['hashes'][0] and old['id']==r['id'] and old['qid']==r['qid']
            key=r['j'],r['hashes'][0]
            if key in by:assert by[key]==old[kind][0]
            by[key]=old[kind][0]
            r[kind]=[by[r['j'],h] for h in r['hashes']]
    return rows,weights
def run(out):
    out.mkdir()
    lock=files()
    rows,w=collect()
    for r in rows:
        for order,k in [(False,'use'),(True,'reverse')]:
            r[k]={name:choose(r,pool,w,order) for name,pool in POOLS.items()}
        for pool in POOLS:
            for k in RULES:
                assert len({r['hashes'][r[s][pool]['choice'][k]] for s in ['use','reverse']})==1
        for name in ['texts','question','prompt']:del r[name]
    assert lock==files()
    write(out/'choices.jsonl',rows)
    counts={pool:sum(r['use'][pool]['choice']['on_ped']>0 for r in rows) for pool in POOLS}
    save(out/'done.json',dict(sources=lock,api=0,counts=counts,hashes={'choices.jsonl':sha(out/'choices.jsonl')}))
    print(counts)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
