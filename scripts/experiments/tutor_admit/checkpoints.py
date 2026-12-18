"""Extra diagnostics on the 68 pupils without same-timestamp ambiguity. Never change the main 140 panel."""
from .analysis import *
from .explicit import status
def audit(o):
    b=o.parent;o.mkdir();ds=rows(b/'bank02/dev.jsonl')
    vis=PRE.parent/'matched420_bupt_20261215_r1/visibility_by_id.jsonl'
    meta={v['id']:v for v in rows(vis)}
    assert len(meta)==140 and sum(x['no_ties'] for x in meta.values())==68
    controls={};manifest={}
    for name in ['parent','live','fixed','once','perm']:
        src=original(b) if name=='parent' else b/'cycle03/result'/(name+'_dev.jsonl')
        records=rows(src);assert len(records)==140
        manifest[name]=digest(src);counts=Counter()
        for t,x in zip(ds,records,strict=True):
            m=meta[t['id']]
            assert x['id']==t['id'] and t['prompt']==x['prompt'] and x['prediction']==t['prediction']==m['pred']
            assert str(m['qid'])==facts(t)[0]
            data=dict(visible=any(facts(t)[1:]),explicit=status(t,x['content']),empty=not x['content'].strip(),
                      outside=x['outside'],silent=x['silent'],limit=len(x['tokens'])==192,tokens=len(x['tokens']))
            counts.update(data)
            add(o/'cases.jsonl',dict(i=t['i'],q=facts(t)[0],name=name,no_ties=m['no_ties'],**data))
        controls[name]=dict(counts)
    write(o/'report.json',dict(vis=digest(vis),controls=controls,source=manifest,sha=digest(o/'cases.jsonl')))
    print(controls)
def sensitivity(o,src):
    b=o.parent;o.mkdir();a=b/'check_dev01'
    assert read(a/'report.json')['sha']==digest(a/'cases.jsonl')
    ix=[x for x in rows(a/'cases.jsonl') if x['name']=='live' and x['no_ties']]
    assert len(ix)==68
    by={(x['i'],x['name']):x for x in rows(b/src/'items.jsonl')}
    out={}
    for g in ('parent','once','fixed','live','perm'):
        items=[by[x['i'],g] for x in ix]
        score=[x['score']['avg'] for x in items if x['score']]
        ds=[(x['q'],by[x['i'],'live']['score']['avg']-x['score']['avg']) for x in items if x['score'] and by[x['i'],'live']['score']]
        out[g]=dict(n=len(score),score=sum(score)/len(score),comparison=paired(ds))
        print(g,out[g])
    write(o/'report.json',out)
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
