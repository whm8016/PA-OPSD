"""Secondary fixed-prediction slices: the extra evidence a full-path lookup could miss."""
from common import *
from panel import Panel
from score import rates
from estimates import describe,paired
def run(out,source_score='structure_score02',coverage='novelty01',fit='structure_fit02'):
    src=source(source_score);cov=source(coverage);raw=source(fit)
    sign(out,[src/'status.json',cov/'status.json',raw/'status.json',source('ms_full01')/'status.json'])
    p=Panel();summary={}
    with np.load(cov/'counts.npz') as counts:
        for sp in SPLITS:
            fs=range(5) if sp=='train' else [5]
            with np.load(src/f'{sp}_samples.npz') as x:
                i=x['i'];y=x['y'];u=x['u'];c=x['cluster'];fresh=x['new']
                assert np.array_equal(fresh,counts['first_cluster'][i])
                mats=[];flag=[]
                for f in fs:
                    with np.load(raw/f'{f}_pred.npz') as b,np.load(raw/f'{f}_flags.npz') as z:
                        assert np.array_equal(b['i'],z['i'])
                        mats.append((b['i'],b['peer']))
                        flag.append({k:z[k] for k in z.files if k!='i'})
                full=np.concatenate([a for a,b in mats]);ids=np.argsort(full)
                ids=ids[np.isin(full[ids],i)]
                assert np.array_equal(i,full[ids])
                h=np.concatenate([b for a,b in mats])[ids]
                for k in ('operation','same_role','same_condition_role','transfer','strict_transfer'):
                    n=counts[k+'_n'][i];origin=counts[k+'_full'][i]
                    for key,mask in [('new_evidence',origin<n),('only_new',(origin==0)&(n>0)),('covered',(origin==n)&(n>0))]:
                        take=mask&fresh
                        tag=f'{sp}_{k}_{key}'
                        if not take.any():
                            summary[tag]=dict(n=0)
                            continue
                        cmp=[(k,b) for b in ('exposure','total',k+'_other',k+'_rotate')]
                        pr={a:x[a][take] for a in set([k]+[b for _,b in cmp])}
                        result=describe(y[take],pr,u[take],p.t[i[take]],h[take],c[take])
                        result['ci']=paired(u[take],c[take],y[take],pr,cmp)
                        result['rates']=rates({a:np.concatenate([z[a] for z in flag])[ids][take] for a in (k+'_other',k+'_rotate')},u[take])
                        ref=read(cov/'summary.json')[k][sp+'_first_cluster']['full']
                        assert result['n']==ref[dict(new_evidence='any_new',only_new='only_new',covered='all_already')[key]]
                        save(out/f'{tag}.json',result)
                        summary[tag]=dict(n=result['n'],people=result['people'],clusters=result['clusters'],mixed=result['within']['people'],
                            errors=result['errors'],paired=result['ci']['loss'][k+'-exposure'])
    save(out/'summary.json',summary);print(summary['dev_same_condition_role_new_evidence'])
