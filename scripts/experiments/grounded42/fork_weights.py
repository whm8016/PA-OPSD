"""Compare supervised target weights at divergence, using ONLY sampled-path probabilities."""
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import R, SRC, TEACHER, dump, lines, read, rows, sha
from .head_weight import coefficients
from .same_prefix import alignment

EPS=1e-5
GROUPS=('clean','math','state')


def decide(p,a,b,eps=EPS):
    """a = one-hot weight. b = whole soft-label weight. Conservatively pad for float roundoff."""
    assert 0 <= p <= 1 and a>0 and b>0 and 0<=eps<.01
    lower,upper=max(0.,p-eps),min(1.,p+eps)
    lo=b*(2*lower-1)-a
    hi=b*upper-a
    assert lo<=hi+1e-15
    verdict='sample' if lo>1e-14 else 'gold' if hi < -1e-14 else 'unknown'
    return dict(p_sample=p,teacher_certifies=lower>.5,ce_weight=a,kl_weight=b,ratio=b/a,
                lo=lo,hi=hi,verdict=verdict)


def scales(c,n,j,logged):
    a=.5/(4*c)
    b=float(coefficients(n,logged)[j])
    uniform=logged/(4*n)
    assert 0<=j<min(c,n) and math.isclose(logged,.5,abs_tol=3e-8,rel_tol=0)
    assert math.isclose(a*c,.125,abs_tol=1e-10)
    assert math.isclose(b,(3 if j<8 else 1)*logged/(4*(n+2*min(n,8))))
    assert math.isclose(4*sum(coefficients(n,logged)),logged)
    return a,b,uniform


def check_vec(fp,seq,meta,rec):
    """Check every available archived sampled-path anchor, including non-fork locations."""
    import torch
    checked=[]
    pos=meta['focus']['sample']
    for arm in GROUPS:
        logits=fp.get_tensor(f"{rec['i']}_{arm}_sample").float()
        assert logits.shape==(152064,)
        old=logits.log_softmax(0)
        # Independently normalize all 152064 values in double precision. Retain the
        # float32 CPU error for replay. Do not change the saved GPU measurements.
        prob=logits.double().log_softmax(0)
        got=prob[seq[pos]].item()
        ref=rec['conditions'][arm]['sample']['lp'][pos]
        assert abs(math.exp(got)-math.exp(ref))<EPS
        checked.append((arm,prob,old,ref))
    return pos,checked


def prepare():
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    v=R/'begin01'
    cfg=read(v/'verified.json')
    assert sha(v/'rows.jsonl')==cfg['rows'] and sha(SRC/'same_prefix.py')==cfg['script']
    assert all(sha(R/f)==s for f,s in cfg['plan'].items())
    j=R/'probe_fit01'
    w=read(j/'verified.json')
    assert w['parent']==TEACHER and w['sha']==sha(j/'result/measurements.jsonl')
    f=j/'result/anchor.safetensors'
    assert w['anchor']==sha(f)
    tr=R/'clean_fit01'
    assert read(tr/'returned.json')['files']['result/rollouts.jsonl']==sha(tr/'result/rollouts.jsonl')
    assert read(j/'payload/bind.json')['sha']['probe.jsonl']==sha(j/'payload/probe.jsonl')
    assert read(R/'weight03/summary.json')['script']==sha(SRC/'head_weight.py')
    out=[];anchors=[];direct=[]
    with safe_open(f,framework='pt',device='cpu') as fp:
        for r,z,meta,m in zip(rows(v/'rows.jsonl'),rows(tr/'result/rollouts.jsonl'),
                      rows(j/'payload/probe.jsonl'),rows(j/'result/measurements.jsonl'),strict=True):
            assert z['id']==meta['id']==m['id'] and m['i']==meta['i']==r['i']==len(out)+1
            g,s=z['gold'],z['tokens']
            assert meta['sample']==s and meta['target']==g[:-1]
            k=alignment(g,s)['split']
            assert k is not None and r['split']['position']==k+1<=8 and r['common']==k
            assert g[k]==r['split']['goal']!=r['split']['sampled']==s[k]
            assert r['split']['ce_norm']==z['ce_gradient'][k]>0 and r['split']['kl_norm']==z['kl_gradient'][k]>0
            a,b,unif=scales(len(g),len(s),k,z['weight'])
            cells={}
            for arm in GROUPS:
                u=m['conditions'][arm]
                assert u['sample']['first']==len(u['prompt'])-1 and len(u['sample']['lp'])==len(s)
                vals=u['sample']
                assert abs(vals['token_logit'][k]-vals['log_z'][k]-vals['lp'][k])<1e-4
                p=math.exp(vals['lp'][k])
                assert p==r['prob'][arm]['sampled']
                cells[arm]={name:decide(p,a,coef) for name,coef in [('actual',b),('uniform',unif)]}
            if r['i']<=4:
                pos,full=check_vec(fp,s,meta,m)
                for arm,lp,old,ref in full:
                    p32,p64=[math.exp(v[s[pos]].item()) for v in (old,lp)]
                    anchors.append(dict(i=r['i'],position=pos+1,arm=arm,gpu=math.exp(ref),
                                        cpu32=p32,cpu64=p64))
                    if k!=pos:continue
                    pg,ps=map(math.exp,(lp[g[k]].item(),lp[s[k]].item()))
                    assert pg+ps<=1+EPS
                    for tag,coef in [('actual',b),('uniform',unif)]:
                        d=cells[arm][tag]
                        exact=coef*(ps-pg)-a
                        assert d['lo']-1e-9<=exact<=d['hi']+1e-9,(r['i'],arm,tag,d,exact)
                        assert d['verdict']=='unknown' or d['verdict']==('gold' if exact<0 else 'sample')
                        gap32=coef*(p32-math.exp(old[g[k]].item()))-a
                        direct.append(dict(i=r['i'],arm=arm,tag=tag,p_gold=pg,p_sample=ps,gap=exact,
                            gap32=gap32,pass32=bool(d['lo']-1e-9<=gap32<=d['hi']+1e-9)))
            out.append(dict(i=r['i'],q=r['q'],position=k+1,goal=r['split']['goal_text'],
                     sampled=r['split']['sampled_text'],ce=len(g),kl=len(s),arms=cells))
    assert len(out)==128 and len(anchors)==12 and len(direct)==12
    return out,anchors,direct

def summarize(cases):
    out={}
    for arm in GROUPS:
        view=[x['arms'][arm] for x in cases]
        z=dict(teacher_certifies=sum(t['actual']['teacher_certifies'] for t in view))
        for tag in ('actual','uniform'):
            part=[t[tag] for t in view]
            z[tag]=dict(verdict=dict(Counter(t['verdict'] for t in part)),ratio=np.quantile(
                          [t['ratio'] for t in part],[0,.5,1]).tolist(),
                          sample_xiao=sum(t['verdict']=='sample' and u['sampled']=='小' for t,u in zip(part,cases,strict=True)))
        z['cross']=dict(Counter(t['actual']['verdict']+'-'+t['uniform']['verdict'] for t in view))
        out[arm]=z
    return out


def main(tag):
    assert re.fullmatch('allocation[0-9]{2}',tag)
    out=R/tag
    out.mkdir()
    cases,anchors,exact=prepare()
    lines(out/'rows.jsonl',cases)
    table=summarize(cases)
    dump(out/'verified.json',dict(script=sha(Path(__file__)),plan=sha(R/'首个分歧的损失核对.md'),
       prefix=sha(R/'begin01/verified.json'),eps=EPS,full_checks=anchors,precise=exact,rows=sha(out/'rows.jsonl'),
       summary=table,fit=128,dev=0,gpu=0,api=0,updates=0))
    print(table)
    print(cases[108]['arms']['clean'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main(*sys.argv[1:])
