"""Separate availability, topic and exact-item prior success."""
from .results import groups
from .metrics import compare
from .io import rows,use,write,sha,lines
from . import SEED

def run(out,*folders):
    meta=dict(seed=SEED,draws=3000)
    contrasts=[('F','T'),('FL','F'),('J0','FL'),('J0','swap'),('J0','sub'),('swap','FL')]
    for folder in folders:
        meta[folder]=sha(use(folder,'predictions.jsonl'))
        for name,data in groups(folder).items():
            changed=[x for x in data if x['other']!=-1]
            r=compare(data,contrasts,3000)
            write(out/(name+'.json'),r)
            subset=compare(changed,contrasts,3000)
            write(out/(name+'_swaps.json'),subset)
            lines(out/(name+'_samples.jsonl'),[dict(i=x['i'],other=x['other'],u=x['u'],q=x['q']) for x in data])
            print(name,len(data),len(changed),r['loss'],subset['delta']['J0-swap']['both'],flush=True)
    write(out/'checks.json',meta)
