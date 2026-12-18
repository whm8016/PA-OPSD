"""Assemble untouched historical generations and masked new training-pool reviews."""
import sys,hashlib,random,json
from pathlib import Path
from collections import Counter,defaultdict
from ..tutor_transfer.lessons import read,rows,write,add,digest,truth,readout,check,bounds,TOK,Tokenizer
from ..tutor_transfer.exposure import elements,hits,exposed,q
from ..tutor_repair.task import facts,split,H
PRE=Path('outputs/pa_opsd/tutor_transfer_20261216_r1')
TEST=('frozen','once','replay')
HIST=('capture02','phase01','phase02','phase03')
def key(i,s):return hashlib.sha256((str(i)+'\n'+s).encode()).hexdigest()
def run(out):
    out.mkdir()
    old=read(PRE/'reconcile01/hashes.json')
    for f,h in old.items():assert digest(f)==h,f
    tr=rows(PRE/'panel01/train.jsonl')
    by={t['i']:t for t in tr}
    dev=rows(PRE/'panel01/dev.jsonl')
    blocked=exposed([elements(t)[0] for t in dev])
    tr_ids={int(i) for i in read(PRE/'judgements0.json')}
    assert len(tr_ids)==34
    people=[t for t in tr if t['i'] in tr_ids]
    assert not any(hits(x,blocked) for t in people for x in elements(t))
    assert not any(t['role']=='confirm' for t in people)
    assert {t['id'].split('||')[0] for t in people}.isdisjoint({t['id'].split('||')[0] for t in dev})
    origins={}
    gens={};known={};unseen={}
    tok=Tokenizer.from_file(str(TOK))
    for n in HIST[:3]:
        gens[n],origins[n]=readout(PRE,n)
    for n in ('phase03',*TEST):
        f=check(PRE/('phase03' if n=='phase03' else 'fit01'))/(('live' if n=='phase03' else n)+'_train.jsonl')
        msgs=rows(f)
        assert [t['id'] for t in tr]==[t['id'] for t in msgs]
        gens[n]={t['i']:r for t,r in zip(tr,msgs,strict=True)}
        origins[n]=digest(f)
    for j,n in enumerate((*HIST,*TEST)):
        marks=read(PRE/f'judgements{j}.json') if j<4 else {}
        for t in people:
            i=t['i'];v=gens[n][i];s=v['content']
            assert t['id']==v['id'] and t['prediction']==v['prediction'] and t['prompt']==v['prompt']
            assert tok.decode(v['tokens'],skip_special_tokens=True)==s
            tag=key(i,s)
            item=dict(key=tag,i=i,text=s)
            if j<4:
                label,note=marks[str(i)]
                assert tag not in known or known[tag][0]==label
                known[tag]=[label,note]
            elif tag not in known:
                unseen[tag]=item
            add(out/'raw.jsonl',dict(**item,arm=n,tokens=v['tokens'],first=truth(t,s)))
    order=sorted(unseen)
    random.Random(1216).shuffle(order)
    order.sort(key=lambda tag:unseen[tag]['i'])
    for idx,h in enumerate(order,1):add(out/'blind.jsonl',dict(j=idx,**unseen[h]))
    for t in people:add(out/'people.jsonl',t)
    write(out/'prior.json',known)
    write(out/'config.json',dict(code=digest(__file__),origins=origins,previous=digest(PRE/'reconcile01/hashes.json'),files={f.name:digest(f) for f in out.iterdir()}))
    print('history unique',len(known),'new',len(unseen),'students',len(people))
if __name__=='__main__':run(Path(sys.argv[1]))
