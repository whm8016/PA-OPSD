"""No API. Read original scores and pair by individual, clustered by current question."""
import re,sys
import numpy as np
from . import *
from ..dk_teacher128.compare import pair
from ..dk_teacher128 import qid,header
from ..paper21.report import math_marks
from ..tutor_loss20.report import matrix

BASELINE=O/'tutor_transfer20_20261220_r1/initial01'
T=O/'tutor_loss20_20261220_r1'
SOURCES={'sft':(BASELINE,None),'b1':(T/'b1_fit01',T/'grades01/b1.jsonl'),'demo':(A/'demo_fit01',A/'eval01/demo.jsonl'),'first':(A/'first_fit01',A/'eval04/first.jsonl'),'kl':(B/'kl_fit02',B/'scores01/kl.jsonl'),'ce':(B/'ce_fit02',B/'scores01/ce.jsonl'),'mix':(B/'mix_fit02',B/'scores01/mix.jsonl')}
def summarize(tag):
    root=R/tag
    root.mkdir()
    dev=rows(A/'first_fit01/payload/dev.jsonl')
    ids=[qid(x) for x in dev]
    mask=np.array(['image_' not in header(x) for x in dev])
    assert mask.sum()==86 and len(dev)==140 and len(set(ids))==92
    base=rows(BASELINE/'result/responses.jsonl')
    assert sha(BASELINE/'verified.json')==read(B/'initial01/verified.json')['verified']
    marks=rows(B/'links01/paired.jsonl')
    output={}
    records=[dict(i=i+1,id=x['id'],q=ids[i],text=bool(mask[i]),arms={}) for i,x in enumerate(dev)]
    for key,(job,src) in SOURCES.items():
        raw=rows(job/'result/responses.jsonl')
        assert len(raw)==140
        if key in ('b1','demo','first'):
            folder=A/('math'+dict(b1='00',demo='01',first='04')[key])
            math=math_marks(folder,dev)[key]
        else:
            local=rows(B/'localdev01'/(key+'.jsonl'))
            assert all(x['reply']==y['content'] and x['id']==y['id'] for x,y in zip(local,raw,strict=True))
        scores=rows(src) if src else [x['arms'][key] for x in marks]
        assert len(scores)==140
        if src:assert all(s['id']==x['id'] for s,x in zip(scores,raw,strict=True))
        for i,(x,z,y,r) in enumerate(zip(raw,base,scores,records,strict=True)):
            assert all(x[k]==z[k] for k in ('id','prompt','prediction')) and x['id']==dev[i]['id']
            if key in ('b1','demo','first'):
                m=math[i]['main'] if mask[i] else None
                e,p=(m=='E',m=='P')
            else:
                assert marks[i]['q']==ids[i] and marks[i]['arms'][key]['scores']==y['scores'] and mask[i]!=marks[i]['image']
                m=local[i]['main']
                e,p=local[i]['error'],local[i]['progress']
            r['arms'][key]=dict(mark=m if mask[i] else None,error=e if mask[i] else None,advance=p if mask[i] else None,
                bracket=bool(re.search(r'\[\d+\]',x['content'])),scores=y['scores'])
        mat=matrix(scores)
        assert np.isfinite(mat).all()
        output[key]=dict(n=140,means=mat.mean(axis=0).tolist(),sha=sha(job/'result/responses.jsonl'),
            bracket=sum(r['arms'][key]['bracket'] for r in records),empty=sum(not y['content'] for y in raw),
            error=sum(bool(r['arms'][key]['error']) for r in records),advance=sum(bool(r['arms'][key]['advance']) for r in records))
    for k,v in output.items():
        for ref in ('sft','b1','demo'):
            a,b=[np.array([sum(r['arms'][j]['scores'][f+'_score'] for f in ['history','strategy','coherence','comprehension'])/4 for r in records]) for j in (k,ref)]
            assert abs(a.mean()-v['means'][0])<1e-8
            v['vs_'+ref]=pair(a,b,ids)
        print(k,v['error'],v['advance'],v['bracket'],v['means'][0],v['vs_sft'])
    lines(root/'paired.jsonl',records)
    dump(root/'verified.json',dict(arms=output,sha=sha(root/'paired.jsonl'),api=0))
if __name__=='__main__':summarize(sys.argv[1])
