"""Check exact first-fork replay for the unchanged parent and the pre-calibration model."""
from .measure import *
from ..tutor_drift.branch import candidate,fork
from ..tutor_handoff.pack import G
from ..tutor_replay.joint_eval import paired
TRACE=BASE.parent/'tutor_drift_20261216_r2/full'

def compare(out):
    torch.set_num_threads(3)
    out.mkdir()
    tr=read(TRACE/'verified.json')
    assert tr['meta']['sha']==sha(F/'receipt.json')==RECEIPT
    assert tr['n']==140 and all(sha(TRACE/k)==v for k,v in tr['hashes'].items())
    prior=lines(G/'generate/responses.jsonl')
    live=lines(F/'live.jsonl')
    w=load_file(F/'1216_live.safetensors')
    v=w['vocab']
    errors=[];stats=[];total=0
    for start in range(0,140,4):
        b=TRACE/f'batch{start:03d}'
        rec=load_file(b.with_suffix('.safetensors'))
        assert prior[start:start+4]==lines(b.with_suffix('.jsonl'))
        for j,z in enumerate(prior[start:start+4]):
            base=z['tokens'];n=len(base);total+=n
            vals={k:x[j,:n] for k,x in rec.items()}
            x,o,idx,s,h=(vals[k] for k in ('logits','other','idx','seen','live'))
            assert vals['y'].tolist()==base
            raw=h.float()@w['B']
            bf=(h.float()@w['B'].bfloat16().float()).bfloat16().float()
            native=bf if h.dtype==torch.bfloat16 else raw
            top=lambda shift:candidate(x,o,idx,v,shift,s)
            for key,shift,true in [('parent',0.,vals['y']),('trained',native,vals['live_top'])]:
                est=top(shift)
                for r in torch.where(est!=true)[0].tolist():
                    step=(x+shift)[r]
                    adj=torch.where(s[r],torch.where(step<0,step*1.05,step/1.05),step)
                    errors.append(dict(i=start+j+1,key=key,step=r,est=int(est[r]),native=int(true[r]),
                        inside_id=int(v[adj.argmax()]),inside=float(adj.max()),outside_id=int(idx[r]),outside=float(o[r]),seen=bool(s[r,adj.argmax()])))
            stats.append(dict(i=start+j+1,dtype=str(h.dtype),observed=fork(base,live[start+j]['tokens']),
                     live=fork(base,vals['live_top'].tolist()),replay=fork(base,top(native).tolist()),
                     parent=fork(base,top(0.).tolist())))
    save(out/'errors.json',errors);save(out/'stats.json',stats)
    print(total,len(errors),errors[:3],sum(x['observed']==x['live'] for x in stats),sum(x['parent'] is not None for x in stats),stats[0]['dtype'])
if __name__=='__main__':compare(BASE/sys.argv[1])
