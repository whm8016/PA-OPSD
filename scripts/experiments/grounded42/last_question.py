"""Training-only replay on the words in the learner's own last question.

The measured quantity is a frozen teacher log-probability shift. It is not
a student parameter gradient, an alternative teacher rollout or a dev grade.
"""
import math
import re
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from . import R, SRC, EOS, TEACHER, read, rows, lines, dump, sha
from . import same_prefix
from .compare import contrast
from .teacher_use import ends_after_new_text
from ..tutor_harness20.design import tokenizer

PROTOCOL = '自写问句核查约定.md'
LABELS = SRC/'last_question.tsv'
LOCKS = {
    R/PROTOCOL:'e9488dc28259e107c7a9096d84ee07a6c96b0c43ff02fae2d5a77d9c85eb59c4',
    LABELS:'86552ec2122fd2db08e1ecea69d2309165d8470769a9d244059e3904dc8719d4',
    R/'begin01/verified.json':'ab49cf46922fab19db75e17c919a1920739218e1a04f00ff52a1f44b12a8bf5d',
    R/'probe_fit01/verified.json':'0df94748be3aa99a2bfaf3bf130ab35625f15aeab28064270203d44d83cff76e',
    R/'clean_fit01/returned.json':'3d455a036daf12e686ea89b1194968c9cbd9e8c62ac2c8384dc25c6007e81357',
}

def last(text):
    end=max(text.rfind('?'),text.rfind('？'))
    if end<0:
        return None
    start=1+max(text.rfind(c,0,end) for c in '。！？!?\n')
    while start<end and text[start].isspace():
        start+=1
    return start,end+1

def body(seq):
    assert seq
    y=seq[:-1] if seq[-1]==EOS else seq
    assert y and EOS not in y
    return y

def byte_codes():
    # Decode ByteLevel BPE pieces without re-encoding sampled, possibly
    # non-canonical token runs. A UTF-8 character can straddle two tokens.
    printable=(*range(33,127),*range(161,173),*range(174,256))
    other=[b for b in range(256) if b not in printable]
    return {**{chr(v):v for v in printable},**{chr(256+i):b for i,b in enumerate(other)}}

def offsets(tok,seq,text):
    code=byte_codes()
    pieces=[bytes(code[c] for c in tok.id_to_token(v)) for v in seq]
    assert all(pieces) and b''.join(pieces)==text.encode('utf8')
    return np.cumsum([0]+list(map(len,pieces))).tolist()

def positions(text,edges,mode='touch'):
    span=last(text)
    if span is None:
        return None
    lo,hi=[len(text[:x].encode('utf8')) for x in span]
    assert edges[0]==0 and edges[-1]==len(text.encode('utf8'))
    assert all(i<j for i,j in zip(edges,edges[1:]))
    assert mode in ('touch','inside')
    where=[k for k,(a,b) in enumerate(zip(edges,edges[1:]))
           if (lo<b and a<hi if mode=='touch' else lo<=a and b<=hi)]
    if not where:
        assert mode=='inside'
        return None
    assert where==list(range(where[0],where[-1]+1))
    return where[0],where[-1]+1

def check_tape(row,key,n):
    t=row[key]
    assert t['first']==len(row['prompt'])-1 and t['last']==len(row['prompt'])+n-2
    assert len(t['lp'])==len(t['log_z'])==len(t['token_logit'])==n
    u=np.asarray(t['lp'],dtype=np.float64)
    assert np.isfinite(u).all() and (u<=1e-6).all()
    assert np.allclose(u,np.subtract(t['token_logit'],t['log_z']),rtol=0,atol=1e-4)
    return u

def describe(seq,change,match,bounds,nonzero,k):
    if bounds is None:
        return None
    a,b=bounds
    assert 0<=a<b<=len(seq)==len(change)==len(match)
    assert all(math.isfinite(v) and v>0 for v in nonzero[a:b]) and len(nonzero[a:b])==b-a
    shift=change[a:b]
    mask=np.asarray(match[a:b],dtype=bool)
    value=float(shift.mean())
    return dict(start=a,end=b,positions=b-a,common=max(0,min(k,b)-a),change=value,
                covered=int(mask.sum()),matched=float(shift[mask].sum()/(b-a)),
                rest=float(shift[~mask].sum()/(b-a)))

def read_complete():
    for f,h in LOCKS.items():
        assert sha(f)==h,f
    e=R/'experience01'
    a=R/'begin01'
    p=R/'probe_fit01'
    c=R/'clean_fit01'
    rec=read(a/'verified.json')
    assert rec['rows']==sha(a/'rows.jsonl') and rec['script']==sha(SRC/'same_prefix.py')
    old=rows(a/'rows.jsonl')
    assert old==same_prefix.records()
    vv=read(p/'verified.json')
    assert vv['parent']==TEACHER and vv['forward']==128
    assert vv['api']==vv['updates']==vv['gradients']==0
    assert sha(e/'probe.jsonl')==sha(p/'payload/probe.jsonl')==read(e/'locked.json')['probe']
    results=[]
    labels=[line.split('\t') for line in LABELS.read_text('utf8').splitlines()]
    tok=tokenizer()
    for t,b,x,y,z,r in zip(old,rows(e/'boundaries.jsonl'),rows(e/'probe.jsonl'),
                           rows(p/'result/measurements.jsonl'),labels,
                           rows(c/'result/rollouts.jsonl'),strict=True):
        i,tag,reason,self_q,gold_q=z
        assert int(i)==t['i']==b['i']==x['i']==y['i']==len(results)+1
        assert x['id']==b['id']==y['id']==r['id'] and b['q']==t['q']
        assert x['sample']==r['tokens'] and x['target']+[EOS]==r['gold']
        assert gold_q==b['good']['fragment'] and tag in {'A','B','U','N'} and reason
        assert (not self_q)==(last(t['self_written']) is None)==(tag=='N')
        item=dict(i=t['i'],q=t['q'],label=tag,note=reason,own=self_q,reviewed=gold_q,
                  stopped=x['sample'][-1]==EOS,split=t['matched'])
        L=t['question']
        for side,words,grad in [('sample','self_written','kl_gradient'),('target','revised','ce_gradient')]:
            seq=body(x[side])
            text=t[words]
            assert tok.decode(seq)==text
            limits=offsets(tok,seq,text)
            here=last(text)
            frag=text[slice(*here)] if here else ''
            if side=='sample':
                assert frag==self_q
            m,n=[y['conditions'][k] for k in ('math','clean')]
            delta=(check_tape(m,side,len(x[side]))-check_tape(n,side,len(x[side])))[:len(seq)]
            hit=ends_after_new_text(n['prompt'],m['prompt'],seq,0,len(seq),4)
            windows=dict(whole=(0,len(seq)),question=positions(text,limits),
                         inside=positions(text,limits,'inside'))
            if side=='sample':
                windows['tail']=(max(0,len(seq)-L),len(seq))
            else:
                start,stop=b['good']['start'],b['good']['end']
                assert stop-start==L and seq[start:stop]==b['good']['token_ids']
                windows['instruction']=(start,stop)
                item['punctuated']=frag
            item[side]={k:describe(seq,delta,hit,w,r[grad],t['matched']) for k,w in windows.items()}
        results.append(item)
    assert len(results)==128 and len({x['q'] for x in results})==57
    assert sum(x['target']['instruction']['positions'] for x in results)==2741
    assert sum(x['target']['instruction']['covered'] for x in results)==476
    assert sum(x['target']['instruction']['common'] for x in results)==0
    return results

def paired(data,s,t):
    valid=[x for x in data if x['sample'][s] is not None and x['target'][t] is not None]
    if not valid:
        return dict(n=0)
    q=[x['q'] for x in valid]
    out=dict(n=len(q),questions=len(set(q)),sample_key=s,target_key=t)
    def avg(v):
        return contrast(v,np.zeros(len(v)),q)
    for side,w in [('target',t),('sample',s)]:
        vec=[x[side][w] for x in valid]
        summary={k:sum(x[k] for x in vec) for k in ['positions','covered','common']}
        summary['change']=avg(np.array([x['change'] for x in vec]))
        summary['match_contribution']=avg(np.array([x['matched'] for x in vec]))
        summary['other_contribution']=avg(np.array([x['rest'] for x in vec]))
        assert math.isclose(summary['change']['mean'],summary['match_contribution']['mean']+
                            summary['other_contribution']['mean'],abs_tol=1e-9)
        out[side]=summary
    out['target_minus_sample']=contrast(np.array([x['target'][t]['change'] for x in valid]),
                                        np.array([x['sample'][s]['change'] for x in valid]),q)
    return out

def summarize(z):
    labels=Counter(x['label'] for x in z)
    groups=dict(bodies=paired(z,'whole','whole'),ends=paired(z,'tail','instruction'),
                main=paired(z,'question','instruction'),both=paired(z,'question','question'),
                inner=paired(z,'inside','instruction'),both_inner=paired(z,'inside','inside'))
    for mark in ['A','B','U','AB']:
        groups[mark]=paired([x for x in z if x['label'] in mark],'question','instruction')
    groups['N_tail']=paired([x for x in z if x['label']=='N'],'tail','instruction')
    n=len(z)
    assert groups['bodies']['n']==groups['ends']['n']==n
    assert groups['main']['n']==n-labels['N']
    assert groups['AB']['n']==labels['A']+labels['B']
    assert groups['A']['n']+groups['B']['n']+groups['U']['n']==groups['main']['n']
    return dict(total=n,labels=dict(labels),end_token=sum(x['stopped'] for x in z),
                shorter=sum(x['sample']['whole']['positions']<x['target']['instruction']['positions'] for x in z),
                by_group=groups)

def run(dest):
    assert re.fullmatch(r'lastread\d{2}',dest)
    root=R/dest
    root.mkdir()
    inputs={str(k):sha(k) for k in LOCKS}
    dump(root/'start.json',dict(inputs=inputs,program=sha(Path(__file__))))
    z=read_complete()
    st=summarize(z)
    lines(root/'rows.jsonl',z)
    assert rows(root/'rows.jsonl')==z
    dump(root/'verified.json',dict(analysis=128,new_fit=0,new_forward=0,dev=0,api=0,
              source=sha(root/'start.json'),rows=sha(root/'rows.jsonl'),seed=42,resamples=20000,**st))
    print(root,st['labels'])
    for k,v in st['by_group'].items():
        if v['n']:
            print(k,v['n'],v['sample']['change']['mean'],v['target']['change']['mean'])

if __name__=='__main__':
    run(sys.argv[1])
