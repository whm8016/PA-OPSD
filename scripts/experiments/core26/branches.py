"""Inspect the first divergence of the four on-policy arms, without running another model.

Read only the actual retained per-logit gradient norms. A difference in norm
does not indicate which word gained or lost probability, or attention paid to it.
"""
from . import R,rows,read,lines,dump,sha
from .plan import verify, DATA
import math,sys

ARMS=('b2','b4','b5','b6')

def compare(traces):
    # The first two batches do not contain any active replacement. The next
    # batch encounters both first changed rows before any new optimizer step.
    assert set(traces)==set(ARMS)
    out=[]
    for i in range(12):
        a,b,c,d=[traces[k][i] for k in ARMS]
        for r in (a,b,c,d):
            assert r['i']==i and r['ce_weight']==r['kl_weight']==.5
            assert r['input_shift_verified'] and r['id']==a['id']
            assert r['prompt']==a['prompt'] and r['tokens']==a['tokens']
            assert r['response']==a['response']
            assert r['kl_range']==[0,len(r['tokens'])]
            assert len(r['kl_gradient'])==len(r['tokens'])
            assert len(r['ce_gradient'])==len(r['gold'])==len(r['keep'])
            assert math.isclose(r['loss'],(r['kl']+r['ce'])/2,abs_tol=1e-7)
            assert all(math.isfinite(t) and t>=0 for t in r['kl_gradient']+r['ce_gradient'])
        for x,y in [(a,b),(c,d)]:
            assert all(x[k]==y[k] for k in ('kl','kl_gradient','teacher','extra'))
        for x,y in [(a,c),(b,d)]:
            assert all(x[k]==y[k] for k in ('gold','keep','ce','ce_gradient'))
        changes=i>=10
        assert (a['teacher']!=c['teacher'])==changes==bool(c['extra']) and not a['extra']
        assert (a['gold']!=b['gold'])==changes
        if not changes:
            assert all(a[k]==d[k] for k in ('ce','ce_gradient','kl','kl_gradient','keep'))
        z=[(u,v) for u,v in zip(a['kl_gradient'],c['kl_gradient'],strict=True)]
        out.append(dict(row=i+1,step=1+i//4,changed=changes,n=len(z),
            ce_full=a['ce'],ce_span=b['ce'],kl_prep=a['kl'],kl_feedback=c['kl'],
            norm_different=sum(u!=v for u,v in z),
            gradient_prep=math.hypot(*a['kl_gradient']),gradient_feedback=math.hypot(*c['kl_gradient']),
            masks=[len(x['keep'])-sum(x['keep']) for x in (a,b)],
            lengths=[sum(x['keep']) for x in (a,b)],teacher_lengths=[len(x['teacher']) for x in (a,c)]))
    return out

def report(tag):
    design=verify()
    assert 'revision' in design
    r=R/'receipt01/verified.json';x=read(r)
    p=R/'full_check01/verified.json';check=read(p)
    assert x['check']==sha(p) and x['same_online'][:12]==list(range(12))
    data=rows(DATA/'fit.jsonl')
    traces={};inputs={}
    for k in ARMS:
        g=R/check['runs'][k];v=read(g/'verified.json')
        assert check['artifacts'][k]==sha(g/'verified.json') and v['teacher_unchanged']
        f=g/'result/rollouts.jsonl'
        assert v['artifacts'][f.name]==sha(f)
        ts=rows(f);assert len(ts)==len(data)==128
        assert all(a['id']==b['id'] and a['i']==b['i']==i for i,(a,b) in enumerate(zip(ts,data,strict=True)))
        inputs[k]=sha(f);traces[k]=ts
    table=compare(traces)
    dest=R/tag;dest.mkdir()
    lines(dest/'rows.jsonl',table)
    dump(dest/'verified.json',dict(plan=sha(R/'plan.json'),receipt=sha(r),cases=[11,12],
        method='First affected batch only. No inference on influence or direction from gradient magnitudes.',
        source=sha(__file__),inputs=inputs,api=0,n=128,controlled=12,table=sha(dest/'rows.jsonl')))
    print(table[-2:])
if __name__=='__main__':report(sys.argv[1])
