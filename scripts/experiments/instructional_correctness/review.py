"""Build offline blind forms and an unblinded transcript reader. No network."""
from .prepare import pack,Path,sys,many,get,write,save,sha
import random,hashlib
from .analyze import rho

def render(dest,mode,data):
    src=Path(__file__).with_name('review.html').read_text('utf8')
    html=src.replace('__DATA__',pack(dict(mode=mode,rows=data)).replace('<',r'\u003c'))
    with (dest/(mode+'.html')).open('x',encoding='utf8') as f:f.write(html)

def blind(p,out):
    out.mkdir()
    jobs=many(p/'jobs.jsonl')
    assert len(jobs)==840
    lookup={}
    for tag,seed in [('A',2157),('B',2158)]:
        rng=random.Random(seed)
        order=rng.sample(jobs,len(jobs))
        codes={hashlib.sha256((tag+x['uid']).encode()).hexdigest()[:20]:x['uid'] for x in order}
        assert len(codes)==len(jobs)
        lookup[tag]=codes
        render(out,tag,[dict(code=code,**x['data']) for code,x in zip(codes,order,strict=True)])
    save(out/'key.json',lookup)

def audit(p,out):
    jobs={x['uid']:x['data'] for x in many(p/'jobs.jsonl')}
    render(out,'audit',[dict(code=x['uid'],**x,**jobs[x['uid']]) for x in many(out/'scores.jsonl')])

def agreement(key_file,scores,afile,bfile,result):
    from sklearn.metrics import cohen_kappa_score
    lookup=get(key_file);data={}
    for file,tag in [(afile,'A'),(bfile,'B')]:
        source=get(file)
        assert source['mode']==tag and set(source['marks'])==set(lookup[tag])
        ds={}
        for code,v in source['marks'].items():
            assert v['reason'].strip() and v['value'] in ['1','2','3','4','5','insufficient','no_content']
            ds[lookup[tag][code]]=int(v['value']) if v['value'].isdigit() else None
        data[tag]=ds
    data['IC']={r['uid']:r['ic'] for r in many(scores)}
    stats={}
    for a,b in [('A','B'),('A','IC'),('B','IC')]:
        x,y=data[a],data[b]
        assert x.keys()==y.keys() and len(x)==840
        ids=[k for k in x if x[k]!=None and y[k]!=None]
        u,v=[x[k] for k in ids],[y[k] for k in ids]
        kappa=float(cohen_kappa_score(u,v,weights='quadratic',labels=[1,2,3,4,5])) if ids and len(set(u+v))>1 else None
        stats[a+'_'+b]=dict(total=len(x),n=len(ids),rho=rho(u,v),weighted_kappa=kappa,
            within_one=sum(abs(x[k]-y[k])<=1 for k in ids)/len(ids) if ids else None,
            availability_disagreement=sum((x[k]==None)!=(y[k]==None) for k in x))
    assert not result.exists()
    save(result,stats)
if __name__=='__main__':
    dict(blind=blind,audit=audit,agreement=agreement)[sys.argv[1]](*map(Path,sys.argv[2:]))
