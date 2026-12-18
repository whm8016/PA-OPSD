"""Global output plus stratified loss decomposition. Secondary analyses kept separate."""
import numpy as np
from . import SEED
from .io import use,rows,read,lines,write,sha
from .metrics import compare
CONTRASTS=[tuple(x.split('-')) for x in ('T-A','J0-T','J-J0','J-T','J-P','O-J','L-O','L-J','L-D','L-B','G-L','X-G','X-XD','X-XB','GBL-GBJ','GBL-L')]

def groups(folder):
    data=rows(use(folder,'predictions.jsonl'))
    assert len(data)==len(set(r['i'] for r in data))
    if len(data)==49096:return {'train':data}
    assert len(data)==29184
    return {'stage':[e for e in data if e['u']<=560],'dev':[e for e in data if e['u']>560]}

def run(out,folder):
    meta=dict(source=sha(use(folder,'predictions.jsonl')),B=3000,seed=SEED,contrasts=CONTRASTS)
    for name,data in groups(folder).items():
        fit=compare(data,CONTRASTS,3000)
        write(out/(name+'.json'),fit)
        print(name,fit['n'],fit['loss'])
        print('L-O',fit['delta']['L-O'],'L-D',fit['delta']['L-D'],flush=True)
        sub={}
        for k,cond in [('fresh',lambda r:r['peer']==0),('rare',lambda r:0<r['peer']<10),
             ('familiar',lambda r:r['peer']>=10),('named',lambda r:r['coded']),
             ('moved',lambda r:r['changed']),('tied',lambda r:r['rotated']),
             ('panel',lambda r:r['prior_index']!=None)]:
            x=[r for r in data if cond(r)]
            if x:sub[k]=compare(x,CONTRASTS,0)
        write(out/(name+'_subsets.json'),sub)
        lines(out/(name+'_samples.jsonl'),[dict(i=r['i'],q=r['q'],u=r['u'],t=r['t'],fold=r['fold']) for r in data])
        meta[name]=dict(n=len(data),changed=sum(e['changed'] for e in data),rotated=sum(e['rotated'] for e in data),
                        donor=sum(e['donor']!=-1 for e in data),coded=sum(e['coded'] for e in data))
    write(out/'checks.json',meta)
