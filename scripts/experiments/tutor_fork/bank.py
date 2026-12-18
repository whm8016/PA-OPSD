"""Read only training-pool transcripts, require byte and token consistency."""
from pathlib import Path
from os.path import commonprefix
import itertools,sys
from ..tutor_repair.task import split,read,rows,digest,add,write,facts
from ..tutor_branch.source import Tokenizer,TOK,truth
P=Path('outputs/pa_opsd')
C=P/'tutor_continuation_20261216_r1'
B=P/'tutor_branch_20261216_r1'
T=P/'tutor_transfer_20261216_r1'
Z=P/'tutor_contrast_20261217_r1'
def files():
    for stage,name in [('capture02','initial'),('phase01','next'),('phase02','next'),('phase03','live_train')]:
        yield T/stage/'result'/(name+'.jsonl')
    for j in range(1,4):yield C/f'cycle0{j}/result/live_train.jsonl'
    yield from sorted((T/'fit01/result').glob('*_train.jsonl'))
    yield from sorted((B/'drop01/result').glob('omit*.jsonl'))
def run(o):
    o.mkdir()
    tok=Tokenizer.from_file(str(TOK))
    d={t['id']:t for t in rows(C/'screen01/feedback.jsonl')}
    assert len(d)==34
    bank={k:{} for k in d};hs={}
    for f in files():
        h=digest(f);assert read(f.parent/'done.json')['hashes'][f.name]==h
        k=str(f.relative_to(P));hs[k]=h
        found=set()
        for v in rows(f):
            if v['id'] not in d:continue
            t=d[v['id']];assert t['prompt']==v['prompt'] and t['prediction']==v['prediction']
            assert t['id'] not in found
            found.add(t['id'])
            assert tok.decode(v['tokens'])==v['content']
            e=bank[t['id']].setdefault(tuple(v['tokens']),dict(i=t['i'],q=facts(t)[0],text=v['content'],tokens=v['tokens'],origin=[]))
            e['origin'].append(k)
        missing=[d[k]['i'] for k in d.keys()-found]
        assert len(missing)==int(f.stem.startswith(('next','omit')))
        add(o/'coverage.jsonl',dict(path=k,found=len(found),missing=missing))
    edges=0;count=0;body=0
    for k,t in d.items():
        vs=list(bank[k].values())
        for j,v in enumerate(vs):
            count+=1;v['j']=j;add(o/'replies.jsonl',v)
        for a,b in itertools.combinations(vs,2):
            p=commonprefix([a['tokens'],b['tokens']]);n=len(p)
            if n==min(len(a['tokens']),len(b['tokens'])):continue
            x=tok.decode(p);start=truth(t,x)
            if not start or '�' in x:continue
            q=x[len(start):]
            edge=dict(i=t['i'],a=a['j'],b=b['j'],n=n,post=q,prefix=p,l=a['tokens'][n],r=b['tokens'][n],left=a['text'][len(x):],right=b['text'][len(x):])
            if not (a['text'].startswith(x) and b['text'].startswith(x)):continue
            add(o/'forks.jsonl',edge);edges+=1;body+=len(q)>=12
    print(len(hs),count,edges,body)
    write(o/'report.json',dict(inputs=hs,replies=count,edges=edges,body=body,people=len(d)))
if __name__=='__main__':run(Path(sys.argv[1]))
