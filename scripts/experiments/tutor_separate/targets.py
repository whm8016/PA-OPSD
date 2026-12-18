"""Recover actual previous labels without inferring targets from model outputs."""
from .audit import *
def run(o):
    o.mkdir();b=o.parent
    cases={v['i']:v for v in rows(b/'source01/cases.jsonl')}
    tok=Tokenizer.from_file(str(TOK));records=[]
    for k in (1,2,3):
        d=T/f'phase0{k}/result'
        assert digest(d/'steps.jsonl')==read(d/'done.json')['hashes']['steps.jsonl']
        for step,t in enumerate(rows(d/'steps.jsonl'),1):
            assert t['tag']=='live' and t['lr']>0
            for i,l in zip(t['people'],t['labels'],strict=True):
                if i not in cases:continue
                ids=[v for v in l if v>=0]
                y=tok.decode(ids)
                record=dict(phase=k,step=step,i=i,ids=ids,target=y,prior=cases[i]['old'],reason=cases[i]['why'])
                records.append(record);add(o/'labels.jsonl',record)
    a=rows(B/'source01/raw.jsonl')
    for i in cases:
        z=[v for v in a if v['i']==i and v['arm'] in ('capture02','phase03','frozen','once')]
        assert len(z)==4
        add(o/'paired.jsonl',dict(i=i,evidence=cases[i],texts={v['arm']:v['text'] for v in z},labels=[v['target'] for v in records if v['i']==i]))
    res=dict(n=len(cases),people=sorted({v['i'] for v in records}),uses=len(records),tokens=sum(len(v['ids']) for v in records),distinct=len({v['target'] for v in records}))
    print(res);write(o/'receipt.json',res)
if __name__=='__main__':run(Path(sys.argv[1]))
