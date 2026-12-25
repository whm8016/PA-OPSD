"""What can be certified from a recorded next-token probability on a real prefix?"""
import math, sys, re
from pathlib import Path
from collections import Counter
from statistics import mean
from . import R, SRC, EOS, START, TEACHER, sha, rows, read, dump, lines, qid, header
from .compare import contrast
from .last_question import check_tape
from ..tutor_harness20.design import tokenizer, encode
import numpy as np

META=Path('data/xes3g5m/official/XES3G5M/metadata/questions.json')
KEYS=('clean','math','state')
DECK=SRC/'math_word.tsv'
PLAN=R/'自写数学词元核查约定.md'
LOCKS={PLAN:'c3156ea04c213bf68ea6274203d1c61b81374b71990444c5e32d14e1d753851d',
       DECK:'36d42d5e34658772943ff2cd307f09d7926d86ecf1c19683b0bece6697918a5c',
       R/'lastread01/verified.json':'55ebbfc3fdab2a41423130a4b8fc643947e74385a7783dccd7f011b0c6c9875b',
       R/'probe_fit01/verified.json':'0df94748be3aa99a2bfaf3bf130ab35625f15aeab28064270203d44d83cff76e',
       SRC/'relations.tsv':'7d1cf6d3025ec4ee679fb8f8e6a0f6123f1b9928772e4e65c450243067fad9dc',
       R/'clean_fit01/returned.json':'3d455a036daf12e686ea89b1194968c9cbd9e8c62ac2c8384dc25c6007e81357'}
STAGE=R/'wordprep02'

def preconditions():
    assert all(sha(f)==v for f,v in LOCKS.items())
    assert sha(R/'lastread01/verified.json')==read(R/'lastcheck01/verified.json')['source']
    for f,h in read(R/'lastread01/start.json')['inputs'].items():
        assert sha(Path(f))==h
    for rel in ('result/rollouts.jsonl','payload/learn.py'):
        path=R/'clean_fit01'/rel
        expected=read(R/'clean_fit01/returned.json')['files'].get(rel)
        if rel=='payload/learn.py':expected=read(R/'plan.json')['components']['learn.py']
        assert sha(path)==expected
    v=read(R/'clean_fit01/verified.json')
    assert v['fit']==128 and v['steps']==32 and v['teacher_frozen']
    assert v['teacher']==TEACHER and v['start']==START
    assert sha(R/'probe_fit01/payload/probe.jsonl')==read(R/'experience01/locked.json')['probe']
    assert sha(R/'targets/clean.jsonl')==read(R/'targets/clean.json')['sha']

def after_swap(tok,tape,j,old,new):
    assert 0<=j<len(tape) and old and new and old!=new and tape[j]!=EOS
    assert tok.decode(tape[j:j+1],skip_special_tokens=False)==old
    m=tok.encode(new,add_special_tokens=False).ids
    assert len(m)==1 and m[0]!=tape[j] and m[0]!=EOS and tok.decode(m)==new
    full=tok.decode(tape)
    a=tok.decode(tape[:j])
    b=tok.decode(tape[j+1:])
    assert full==a+old+b
    alt=tape[:j]+m+tape[j+1:]
    assert tok.decode(alt)==a+new+b and len(alt)==len(tape)
    assert [k for k,(l,r) in enumerate(zip(alt,tape)) if l!=r]==[j]
    return dict(prior=a,original=old,substitute=new,following=b,token=tape[j],other=m[0])

def prepare():
    preconditions()
    tok=tokenizer()
    lab=DECK.read_text('utf8').splitlines()
    meta=read(META)
    preview=[]
    for i,(s,x,t,b) in enumerate(zip(lab,rows(R/'targets/clean.jsonl'),
                      rows(R/'clean_fit01/result/rollouts.jsonl'),
                      rows(R/'probe_fit01/payload/probe.jsonl'),strict=True),1):
        k,flag,pos,old,new,reason=s.split('\t')
        assert int(k)==i==b['i'] and flag in set('CDEFN') and reason
        assert b['id']==x['id']==t['id'] and b['sample']==t['tokens']
        assert t['prompt']==encode(x['public']) and t['teacher']==encode(x['teacher'])
        assert len(t['kl_gradient'])==len(t['tokens']) and min(t['kl_gradient'])>0
        assert len(t['ce_gradient'])==len(t['gold']) and min(t['ce_gradient'])>0
        assert t['keep']==[1]*len(t['gold']) and math.isclose(t['weight'],.5,abs_tol=3e-8)
        q=qid(x)
        u=dict(i=i,q=q,flag=flag,image='image_' in header(x),reason=reason,
               problem=header(x).split('知识点:')[0].strip(),depends=flag in ('D','F'),
               position=int(pos),sample=tok.decode(t['tokens']))
        assert q in meta
        if flag=='N':
            assert int(pos)==0 and old==new==''
        else:
            j=int(pos)-1
            u.update(after_swap(tok,t['tokens'],j,old,new))
            assert u['prior']+old+u['following']==u['sample']
            u.update(incorrect=flag in ('E','F'),direct=t['kl_gradient'][j],
                     direct_index=len(t['prompt'])-1+j,kl_length=len(t['tokens']))
        preview.append(u)
    assert len(preview)==128 and len(set(v['q'] for v in preview))==57
    assert Counter(x['flag'] for x in preview)==dict(C=27,D=50,E=7,F=9,N=35)
    assert sum(x['image'] for x in preview)==46
    return preview

def stage():
    a=prepare()
    first=R/'wordprep01'
    assert sha(first/'initial.py')==read(first/'locked.json')['program']
    assert sha(first/'spans.jsonl')==read(first/'locked.json')['spans']
    assert a==rows(first/'spans.jsonl')
    STAGE.mkdir()
    lines(STAGE/'spans.jsonl',a)
    lock=dict(n=len(a),coverage=sum(bool(x['position']) for x in a),api=0,updates=0,forward=0,
              source={str(f):h for f,h in LOCKS.items()},catalog=sha(META),program=sha(Path(__file__)),
              spans=sha(STAGE/'spans.jsonl'),labels=dict(Counter(v['flag'] for v in a)))
    dump(STAGE/'locked.json',lock)
    print(lock['labels'],lock['spans'])

def over(p):
    assert math.isfinite(p) and 0<=p<=1
    # Signed lower bound for p(recorded) - p(any other single token).
    # Non-positive means the recorded word has no certified strict advantage.
    return 2*p-1.

def one(u,tape,v,k):
    j=u['position']-1
    seq=tape['sample']
    assert j>=0 and seq[j]==u['token'] and len(seq)==u['kl_length']
    assert v['prompt']==encode(tape['prompts'][k])
    arr=check_tape(v,'sample',len(seq))
    assert v['sample']['first']+j==len(v['prompt'])+j-1
    p=math.exp(arr[j])
    q=math.exp(v['sample']['token_logit'][j]-v['sample']['log_z'][j])
    assert abs(p-q)<1e-4 and (p>.5)==(q>.5)
    return dict(p=p,margin_lower=over(p),certified=over(p)>0,first=v['sample']['first'],
                index=v['sample']['first']+j)

def paired(local):
    if not local:return dict(n=0)
    q=[x['q'] for x in local]
    z=dict(n=len(local),q=len(set(q)),image=sum(u['image'] for u in local),
           depends=sum(u['depends'] for u in local),arms={},changes={})
    for k in KEYS:
        p=[x[k]['p'] for x in local]
        z['arms'][k]=dict(mean=mean(p),majority=sum(t>.5 for t in p),min_half_distance=min(abs(t-.5) for t in p))
    for k,b in [('math','clean'),('state','math')]:
        a,d=[np.array([x[tag]['p'] for x in local]) for tag in (k,b)]
        if len(set(q))>=2:
            stats=contrast(a,d,q)
        else:
            stats=dict(mean=float(np.mean(a-d)),ci=None,win=int((a>d).sum()),tie=int((a==d).sum()),loss=int((a<d).sum()))
        stats.update(gained=int(np.sum((a>.5)&(d<=.5))),lost=int(np.sum((a<=.5)&(d>.5))))
        assert stats['gained']-stats['lost']==z['arms'][k]['majority']-z['arms'][b]['majority']
        z['changes'][k+'-'+b]=stats
    return z

def read_scores(tag):
    assert re.fullmatch('wordread[0-9]{2}',tag) and STAGE.is_dir()
    lock=read(STAGE/'locked.json')
    assert lock['program']==sha(Path(__file__)) and lock['spans']==sha(STAGE/'spans.jsonl')
    assert lock['catalog']==sha(META)
    src=rows(STAGE/'spans.jsonl')
    assert src==prepare()
    job=R/'probe_fit01'
    v=read(job/'verified.json')
    assert v['forward']==128 and v['parent']==TEACHER and v['gradients']==v['api']==v['updates']==0
    assert v['sha']==sha(job/'result/measurements.jsonl')
    result=[]
    for u,x,y in zip(src,rows(job/'payload/probe.jsonl'),rows(job/'result/measurements.jsonl'),strict=True):
        assert u['i']==x['i']==y['i'] and x['id']==y['id']
        if u['flag']!='N':
            for k in KEYS:u[k]=one(u,x,y['conditions'][k],k)
            u['math_change']=u['math']['p']-u['clean']['p']
            u['state_change']=u['state']['p']-u['math']['p']
        result.append(u)
    dest=R/tag
    dest.mkdir()
    lines(dest/'rows.jsonl',result)
    sub={k:paired([x for x in result if x['flag'] in k]) for k in ('CD','EF','C','D','E','F')}
    for key in ('CD','EF'):
        z=[u for u in result if u['flag'] in key]
        for t,keep in [('plain',lambda x:not x['image']),('image',lambda x:x['image']),
                       ('without32',lambda x:x['i']!=32)]:
            sub[key+'_'+t]=paired([x for x in z if keep(x)])
    assert sub['CD']['n']+sub['EF']['n']==lock['coverage']
    assert all(u['direct']>0 for u in result if u['flag']!='N')
    info=dict(n=128,nq=57,missing=35,new_forward=0,new_fit=0,dev=0,api=0,teacher=TEACHER,
              program=sha(Path(__file__)),locked=sha(STAGE/'locked.json'),seed=42,src=v['sha'],
              rows=sha(dest/'rows.jsonl'),subgroups=sub)
    dump(dest/'verified.json',info)
    print('done',tag,'n',info['n'])

if __name__=='__main__':
    if sys.argv[1:]==['stage']:stage()
    else:read_scores(sys.argv[1])
