"""Extract a worked example of two real prefixes, without identifiers or inferred student logits."""
import math,sys
from . import R,SRC,read,rows,sha,dump,EOS
from ..tutor_harness20.design import tokenizer,encode

def example():
    f=R/'clean_fit01';a=f/'result/rollouts.jsonl'
    i=33
    assert sha(a)==read(f/'returned.json')['files']['result/rollouts.jsonl']
    r=rows(a)[i]
    v=rows(R/'targets/clean.jsonl')[i]
    z=rows(R/'experience01/boundaries.jsonl')[i]
    assert r['id']==z['id']==v['id'] and z['i']==34 and z['q']=='3257'
    assert r['prompt']==encode(v['public']) and r['teacher']==encode(v['teacher'])
    assert r['weight']==.5 and math.isclose(r['ce']+r['weight']*r['kl'],r['loss'])
    assert z['bad']['start']==17 and z['bad']['end']==25
    assert r['gold'][-1]==EOS and len(r['keep'])==len(r['gold']) and min(r['keep'])==1
    def sequence(field,start,end,grad):
        s=r[field];a=tokenizer().decode(s[:start])
        tokens=[tokenizer().decode([x]) for x in s[start:end]]
        assert a+''.join(tokens)==tokenizer().decode(s[:end]) and '\ufffd' not in a+''.join(tokens)
        g=r[grad][start:end]
        assert len(s)==len(r[grad]) and min(g)>0
        return dict(before=a,start=start+1,words=tokens,positions=len(s),direct_grad_norm=g)
    ce=sequence('gold',52,61,'ce_gradient')
    kl=sequence('tokens',17,25,'kl_gradient')
    assert ce['before']+''.join(ce['words'])==v['content']
    assert ''.join(kl['words'])==z['bad']['fragment']=='准确地把对角线乘起来'
    return dict(row=34,batch=9,q=z['q'],ce=ce,online=kl,rollouts=sha(a),
                objective=dict(ce_weighted=r['ce'],kl=r['kl'],weight=r['weight'],total=r['loss']))

def proof(folder,output):
    assert folder.isalnum() and output.isalnum()
    s=example()
    p=R/folder
    x=read(p/'stats.json')
    primary=folder.startswith('check')
    if primary:
        from .adapt import CONDITIONS
        runs=[('probe_fit01',x['verified'])]
    else:
        assert x['anchor_matches']==128
        runs=list(zip(x['run'],x['verified'],strict=True))
    assert x['source']==sha(p/'rows.jsonl')
    data=rows(p/'rows.jsonl')[33]
    assert data['i']==34 and data['risk']=='过程'
    values={}
    roll=rows(R/'clean_fit01/result/rollouts.jsonl')[33]
    for n,signature in runs:
        h=R/n
        assert signature==sha(h/'verified.json')
        ok=read(h/'verified.json')
        assert not ok['updates'] and ok['forward']==128
        assert ok['sha']==sha(h/'result/measurements.jsonl')
        y=rows(h/'result/measurements.jsonl')[33]
        t=rows(h/'payload/probe.jsonl')[33]
        assert t['id']==roll['id']==data['id']==y['id']
        assert t['sample']==roll['tokens'] and t['target']==roll['gold'][:-1]
        assert y['conditions']['clean']['prompt']==roll['teacher']
        for k,u in y['conditions'].items():
            assert u['sample']['first']==len(u['prompt'])-1
            a=u['sample']['lp'][17:25]
            assert len(a)==8 and abs(sum(a)/8-data['arms'][k]['fault'])<1e-8
            if k in values:assert k=='clean' and values[k]==a
            values[k]=a
    if primary:assert list(values)==list(CONDITIONS)
    else:assert len(values)==9
    s.update(lp=values,probability={k:list(map(math.exp,x)) for k,x in values.items()},
        checks=sha(p/'stats.json'),script=sha(SRC/'teaching_case.py'),program='clean_fit01',
        note='Teacher distributions re-read with identical sampled prefixes. No estimated student probabilities.')
    target=R/output
    target.mkdir()
    dump(target/'example.json',s)
    print(s['online']['before'],s['online']['words'])
    for k,v in s['probability'].items():print(k,[round(t*100,6) for t in v])
    print('proof',sha(target/'example.json'))
if __name__=='__main__':proof(*sys.argv[1:])
