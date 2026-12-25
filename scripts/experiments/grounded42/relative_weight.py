"""Length denominators in the actual joint runs. Never borrow logits across runs."""
import math
import re
import statistics
import sys
from pathlib import Path

from . import R,SRC,J,EOS,read,rows,lines,dump,sha
from .same_prefix import alignment


def weights(n,m,w):
    assert n>1 and m>0 and abs(w-.5)<=3e-8
    h=min(m,8)
    # normalization of the stored loss, per student, with four active groups.
    ce=.5/(4*n)
    late=w/(4*(m+2*h))
    early=3*late
    uniform=w/(4*m)
    assert math.isclose(n*ce,.125) and math.isclose(h*early+(m-h)*late,w/4)
    assert math.isclose(m*uniform,w/4)
    return dict(ce=ce,early=early,ratio=early/ce,flat=uniform/ce,late=late/ce if m>h else None)


def analyze(tag):
    out=R/tag
    assert re.fullmatch('denominator[0-9]{2}',tag)
    out.mkdir()
    v=read(R/'attest06/verified.json')
    stats=read(R/'pair06/stats.json')
    assert v['stats']==sha(R/'pair06/stats.json')
    assert stats['answers']==sha(R/'pair06/answers.jsonl')
    answers=rows(R/'pair06/answers.jsonl')
    assert len(answers)==140
    s=read(R/'allocation02/verified.json')
    assert s['rows']==sha(R/'allocation02/rows.jsonl') and sha(SRC/'same_prefix.py')==read(R/'begin01/verified.json')['script']
    known=rows(R/'allocation02/rows.jsonl')
    batches={'a':J/'a02','b':J/'b02','clean':R/'clean_fit01','math':R/'math_fit02'}
    training={'a':J/'a.jsonl','b':J/'b.jsonl','clean':R/'targets/clean.jsonl','math':R/'targets/math.jsonl'}
    # The verified payload is authoritative, including the explicit EOS target.
    logs={};result={};sources={}
    for k,b in batches.items():
        f=b/'result/rollouts.jsonl'
        c=b/'payload/fit.jsonl'
        confirm=read(b/'verified.json')
        assert sha(f)==read(b/'returned.json')['files']['result/rollouts.jsonl']
        assert confirm['sha']==stats['stats'][k]['sha']==sha(b/'result/responses.jsonl')
        assert confirm['start']==read(R/'technical02/math.json')['formal']['start']
        assert sha(c)==read(b/'payload/bind.json')['sha']['fit.jsonl']
        logs[k]=rows(f)
        assert len(logs[k])==len(known)==128
        assert rows(training[k])==rows(c)
        sources[k]=dict(rollouts=sha(f),payload=sha(c),run=b.as_posix(),validation=sha(b/'verified.json'))
        data=[]
        for i,(x,g) in enumerate(zip(logs[k],rows(c),strict=True),1):
            assert x['id']==g['id']==logs['a'][i-1]['id']
            assert x['prompt']==logs['a'][i-1]['prompt'] and x['gold'][-1]==EOS
            if i<=4:assert x['tokens']==logs['a'][i-1]['tokens']
            if k=='math':assert x['gold']==logs['clean'][i-1]['gold']
            n,m=len(x['gold']),len(x['tokens'])
            assert x['keep']==[1]*n and len(x['kl_gradient'])==m and len(x['ce_gradient'])==n
            assert math.isclose(.5,x['weight'],abs_tol=3e-8) and math.isclose(x['loss'],x['ce']+x['weight']*x['kl'])
            r=weights(n,m,x['weight'])
            a=alignment(x['gold'],x['tokens'])
            if k=='clean':
                z=known[i-1]
                assert z['i']==i and a['split']+1==z['position']
                assert math.isclose(z['arms']['clean']['actual']['ratio'],r['ratio'])
                assert math.isclose(z['arms']['clean']['uniform']['ratio'],r['flat'])
            data.append(dict(i=i,n=n,m=m,teacher_starts=g['content'].startswith('小同学'),
                      sample_starts=x['response'].startswith('小同学'),**r,**a))
        assert sum(y['n'] for y in data)==confirm['ce']
        assert sum(y['m'] for y in data)==confirm.get('online',confirm.get('kl'))
        assert confirm['steps']==32 and confirm['n']==140
        assert confirm['teacher']==read(R/'technical02/math.json')['formal']['teacher']
        result[k]=dict(n=len(data),dev=len(answers),ce=confirm['ce'],kl=sum(y['m'] for y in data),
            first=sum(y['common']==0 for y in data),same_context=sum(y['same_context'] for y in data),
            target=sum(y['teacher_starts'] for y in data),sample=sum(y['sample_starts'] for y in data),
            deployed=sum(y[k]['content'].startswith('小同学') for y in answers),
            median={q:statistics.median(y[q] for y in data if y[q] is not None) for q in ('n','m','ratio','flat','late')},
            first4=[(y['i'],y['n'],y['m'],y['ratio']) for y in data[:4]])
        lines(out/(k+'.jsonl'),data)
        sources[k]['computed']=sha(out/(k+'.jsonl'))
        print(k,result[k])
    dump(out/'verified.json',dict(script=sha(Path(__file__)),sources=sources,plan=sha(R/'开头权重分母约定.md'),
              fit=128,dev=140,results=result,inputs=v['stats'],api=0,updates=0,gpu=0))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    analyze(*sys.argv[1:])
