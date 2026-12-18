"""Separate the accuracy of batch-level forecasts from within-batch error identification."""
from common import *
from components import compute
from panel import Panel
from score import load
def run(out,mode='initial',check='part_check01',more='structure_score01',neural='seqscore01'):
    assert mode in ('initial','precise','sequence','combined')
    checkfile(HERE/'components.py',read(source(check)/'config.json')['code']['components.py'])
    assert read(source(check)/'verified.json')['verified']
    pre=mode in ('precise','combined')
    tr,ext,score=[source(t) for t in (['ms_train01','ms_ext01','ms_score01'] if pre else ['train01','external01','score01'])]
    files=[tr,ext,score,source(check)]
    if mode=='combined':files.append(source(more))
    if mode in ('combined','sequence'):files.append(source(neural))
    sign(out,[r/'status.json' for r in files]+[DOC/'批次计分分解.md'])
    p=Panel();agg=[];saved=[]
    for sp in SPLITS:
        d,pr,_=load(p,tr if sp=='train' else ext,'A',sp)
        pairs=[('total','opportunity'),('legacy','total'),('path','path_opp'),('op','op_opp'),('goal','goal_opp')]
        if mode=='combined':
            with np.load(source(more)/f'{sp}_samples.npz') as nw:
                assert np.array_equal(nw['i'],d['i']) and np.array_equal(nw['y'],d['y'])
                for k in ['route','static','exposure','joint','operation','same_role','transfer']:pr['new_'+k]=nw[k]
                pairs+=[('new_'+a,'new_'+b) for a,b in [('static','route'),('exposure','static'),('joint','exposure'),('operation','exposure'),('same_role','exposure'),('transfer','exposure')]]
        if mode in ('combined','sequence'):
            with np.load(source(neural)/f'{sp}_samples.npz') as z:
                assert np.array_equal(z['i'],d['i']) and np.array_equal(z['y'],d['y'])
                for k in ['plain','gru','akt','semantic','math','fusion']:pr[k]=z[k]
                pairs+=[('gru','plain'),('akt','plain'),('semantic','akt'),('math','akt'),('fusion','semantic'),('fusion','plain'),('fusion','legacy')]
        pp={k:pr[k] for k in sorted({k for pair in pairs for k in pair})}
        ref=read(score/f'A_{sp}.json')
        np.savez_compressed(out/f'{sp}_samples.npz',**d,**pp)
        for mixed in [False,True]:
            z=compute(d['u'],d['t'],d['cluster'],d['y'],pp,pairs,mixed)
            if not mixed:
                for k in ref['loss'].keys()&pp.keys():assert abs(z['levels'][k]['total']-ref['loss'][k])<1.e-12
            group='mixed' if mixed else 'all'
            save(out/f'{sp}_{group}.json',z)
            rec=z['contrasts']['total-opportunity']
            print(sp,group,z['n'],z['mixed'],[v['estimate'] for v in rec.values()],flush=True)
            agg.append(dict(sp=sp,group=group,summary=rec,n=z['n'],batches=z['batches'],mixed=z['mixed']))
    save(out/'summary.json',agg)
