"""Freeze two-draft predictions before reading independent review outcomes."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction import DictVectorizer
from ..tutor_handoff.pack import ROOT,G,ends,question,rows,load,dump,digest,write
from .active import V,screened,covariates,visible,hazard,fit
from .score import D

S=ROOT/'tutor_spill_20261216_r1'
def run(out,small):
    out.mkdir()
    root=out.parent
    a=root/'active01'
    for f,h in load(a/'lock.json').items():assert digest(Path(f))==h
    src=S/'check_full/generated'
    inputs=load(src/'done.json')
    assert inputs['base']==load(D/'check_full03/generated/done.json')['base']
    arms=['scale','cal','base']
    sets={}
    for arm in arms:
        f=src/(arm+'.jsonl')
        assert digest(f)==inputs[arm]
        sets[arm]=rows(f)
    pub=rows(G.parent/'panel01/inputs/dev.jsonl')
    dev=[];records=[]
    for j,x in enumerate(pub,1):
        q,stem=question(x)
        if 'image_' in stem:continue
        for name in arms:
            r=sets[name][j-1]
            assert all(r[k]==sets['base'][j-1][k] for k in ('id','prediction','prompt'))
            assert x['id']==r['id'] and r['prediction']==x['prediction']
            dev.append(dict(q=q,i=j,stem=stem,t=r['content'],ends=ends(r['content'])))
            records.append(dict(i=j,q=q,arm=name,scores={},length=len(r['content'])))
    assert len(dev)==86*3
    tr=screened(V/'pack02','train')
    saved=rows(a/'train.jsonl')
    assert all(t['q']==u['q'] and t['t']==u['t'] and t['e']==u['e'] and (not t['p'] or not t['e'] or t['p']<t['e']) for t,u in zip(tr,saved,strict=True))
    ws=np.load(a/'heads.npz')
    report=[];weights={}
    for kind in ('rich','len'):
        fts=[covariates(r,kind) for r in tr+dev]
        vec=DictVectorizer().fit([v for z in fts[:77] for v in z])
        assert vec.get_feature_names_out().tolist()==load(a/(kind+'.json'))
        x=[vec.transform(z) for z in fts]
        for event in rows(a/'rounds.jsonl'):
            key=event['key'];policy,seed,epoch=key.split('_')
            if (policy=='length')!=(kind=='len') or (policy!='all' and epoch!='3'):continue
            if small and seed!='1216':continue
            coef=[ws[key]]
            for target in ['p','d']:
                xs=[m[:r['e']-1] if target=='p' and r['e'] else m for m,r in zip(x[:77],tr,strict=True)]
                ids=[j for j in event['reviewed'] if xs[j].shape[0]]
                w,check=fit(xs,[r[target] for r in tr],ids)
                coef.append(w)
                weights[key+'_'+target]=w
                report.append(dict(key=key,target=target,ids=ids,fit=check))
            for rec,mat in zip(records,x[77:],strict=True):
                e,p,d=(hazard(mat@w-2)['none'] for w in coef)
                rec['scores'][key]=dict(noerror=e,progress=1-p,noleak=d,rank=e*(1-p)*d)
    if not small:
        for curr,old in zip(records,rows(root/'trial01/pred.jsonl'),strict=True):
            assert all(curr['scores'][k]==v for k,v in old['scores'].items())
    np.savez_compressed(out/'heads.npz',**weights)
    write(out/'pred.jsonl',records);write(out/'fit.jsonl',report)
    dump(out/'lock.json',{str(f):digest(f) for f in [a/'lock.json',src/'done.json',Path(__file__),root/'异稿约定.md',*out.iterdir()]})
    print(len(records),len(report),report[0])
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('small','full')
    run(Path(sys.argv[1]),sys.argv[2]=='small')
