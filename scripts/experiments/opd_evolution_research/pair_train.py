"""Compare mathematical progress, content and length of training prefixes. One person per row."""
from .common import *
from .score import paired
import re
def run(out,fixed,live):
    arms={}
    cols=('tokens','chars','ask','citations','mastery','question','eq','finished','correct','error','answer','uncertain','capped','empty')
    for arm,src in [('fixed',fixed),('live',live)]:
        info=read(use(src,'info.json'))
        stamp=read(use(info['source'],'verified.json'))
        assert stamp['seed']=='42' and stamp['ok'] and stamp['mode']=='formal'
        drafts={v['idx']:v for v in rows(use(info['mask'],'drafts.jsonl'))}
        data={}
        for v in rows(use(src,'samples.jsonl')):
            z=drafts[v['idx']]
            assert v['text']==z['content'] and v['label']==arm+'_42'
            t=v['text']
            data[v['idx']]={k:v[k] for k in ('q','idx','cluster','u','text','finished','correct','error','answer','uncertain','tag','capped','empty')}
            data[v['idx']].update(step=z['step'],tokens=len(z['tokens']),chars=len(t),ask=int(bool(re.search('[？?]',t))),
                question=len(re.findall('[？?]',t)),citations=int(bool(re.search(r'\[\d+\]',t))),
                mastery=int('掌握' in t),eq=int(bool(re.search('[=＝]',t))))
        arms[arm]=data
    a,b=arms['fixed'],arms['live']
    assert len(a)==len(b)==32 and set(a)==set(b)
    both=[]
    for i,x in a.items():
        y=b[i]
        assert all(x[k]==y[k] for k in ('idx','q','u','cluster','step'))
        assert (x['text']==y['text'])==(x['step']==1)
        assert x['step']!=1 or x['tag']==y['tag']
        both.append(dict(idx=i,q=x['q'],cluster=x['cluster'],step=x['step'],fixed=x,live=y,
                        **{k:y[k]-x[k] for k in cols}))
    groups={}
    for name,ids in [('all',both),('changed',[v for v in both if v['step']>1]),
        ('later',[v for v in both if v['step']>4])]:
        g=paired(ids,cols)
        g['inc']={k:sum(x[k]>0 for x in ids) for k in cols}
        g['dec']={k:sum(x[k]<0 for x in ids) for k in cols}
        g['raw']={a:{k:sum(x[a][k] for x in ids) for k in cols} for a in ('fixed','live')}
        groups[name]=g
        print(name,g['raw'],g['inc']['finished'],g['dec']['finished'])
    write(out/'summary.json',groups)
    lines(out/'samples.jsonl',both)
    write(out/'info.json',dict(fixed=fixed,live=live,api=0,updates=0,scope='training-only',draw='42'))
