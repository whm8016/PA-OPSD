"""Secondary intervention: same event, same question, change only the named unknown."""
from .common import *
from .controls import at
from .equation import root,assess
from .prepare import render
from tokenizers import Tokenizer

def run(out,panel):
    spec=read(use(panel,'verified.json'))
    tok=Tokenizer.from_file(str(TOK))
    data=rows(use(panel,'ext.jsonl'))
    original={x['i']:x for x in rows(use(spec['panel'],'ext.jsonl'))}
    table={x['q']:x for x in rows(use(spec['roles'],'samples.jsonl'))}
    changed={}
    for row in (DIR/'alternative.tsv').read_text('utf8').splitlines():
        q,role,ref,transfer,n=row.split('\t')
        assert q not in changed and q in {x['q'] for x in data}
        n=int(n);v=table[q];x=v['base']
        assert v['role']!=role and x!=n
        assert n==root(ref) and assess(ref,n)['correct'] and at(ref,n)==0 and at(ref,n+1)!=0
        assert at(transfer+'='+str(n),x)==0 and at(transfer+'='+str(n),x+1)!=0
        changed[q]=dict(q=q,old=v['role'],old_value=x,role=role,ref=ref,transform=transfer,base=n)
    alt=[];pairs=[]
    for t in data:
        if t['q'] not in changed:continue
        z=changed[t['q']]
        r=table[t['q']]
        new=render(tok,original[t['i']],dict(r,role=z['role']),{},False)
        assert 'gold' not in new and new['private']=={} and set(new['head'])=={'P'}
        assert t['msg'][0]==new['msg'][0] and t['suffix']==new['suffix']
        old=t['msg'][-1]['content']
        assert old.replace('请设'+z['old']+'为 x','请设'+z['role']+'为 x')==new['msg'][-1]['content']
        alt.append(new)
        pairs.append(dict(i=t['i'],u=t['u'],cluster=t['cluster'],**z))
    lines(out/'samples.jsonl',pairs)
    lines(out/'rephrased.jsonl',alt)
    s=dict(n=len(alt),nq=len(changed),nc=len({x['cluster'] for x in alt}),
           excluded=sorted({x['q'] for x in data}-set(changed)),panel=panel,
           ts=sha(DIR/'alternative.tsv'),api=0)
    write(out/'verified.json',s);print(s)
