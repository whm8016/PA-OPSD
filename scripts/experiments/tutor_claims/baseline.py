"""Transfer one constant per readout from the *parent's* training-side admission pool."""
from pathlib import Path
import sys
import numpy as np
from .profiles import one
from .calibrate import test
from ..tutor_repair.task import rows,read,write,add
from ..tutor_repair.measure import interval

def run(o,stage,out,calibration='gpu_calibration02'):
    assert calibration in ('gpu_calibration01','gpu_calibration02')
    out.mkdir()
    assert read(o/stage/'verified.json')['ok']
    cpu=stage.startswith('cpu_full')
    group='admit' if cpu else 'gate' if stage.startswith('gate') else 'dev'
    prior=read(o/('cpu_calibration01' if cpu else calibration)/'summary.json')
    meta=read(o/'cross01/metadata.json')[group]
    models=['start','live','fixed'] if cpu else ['start','live','fixed','ce','random']
    result={}
    for form in ['mean','total']:
        settings=prior[('start' if cpu else 'confirm')+'_'+form]
        th=np.array([settings['folds'][m['cur']]['threshold'] if cpu else settings['fit_all'] for m in meta])
        table={}
        ok={}
        for arm in models:
            x,r=[rows(o/stage/'result'/(arm+str(i)+'.jsonl')) for i in (0,1)]
            assert len(x)==len(r)==len(meta) and all(m['rank']==p['key']==t['key'] for m,p,t in zip(meta,x,r))
            y=np.array([p['signs']*2 for p in x])
            s=np.array([one(p,form)['cell']+one(t,form)['cell'] for p,t in zip(x,r)])*y
            table[arm]=dict(raw=test(s,y,meta,np.zeros(len(x))),parent_threshold=test(s,y,meta,th))
            ok[arm]=((s*y)>0).all(1)
            ok[arm+'-centered']=((s-th[:,None])*y>0).all(1)
            for j,m in enumerate(meta):
                add(out/(arm+'_'+form+'.jsonl'),dict(key=m['rank'],qid=m['cur'],threshold=float(th[j]),
                    raw=s[j].tolist(),signs=y[j].tolist(),pass_raw=bool(ok[arm][j]),pass_adjusted=bool(ok[arm+'-centered'][j])))
        for arm in models[1:]:
            table[arm+'_vs_calibrated_start']=interval(ok[arm].astype(int)-ok['start-centered'].astype(int),[m['cur'] for m in meta])
        result[form]=table
        print(form,[(k,table[k]['raw']['both'],table[k]['parent_threshold']['both']) for k in models])
    write(out/'summary.json',result)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),*sys.argv[4:])
