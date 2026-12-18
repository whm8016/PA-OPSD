"""Compare actual on-policy historical errors with the uncut verified positive response.
No labels are added to training. This runs on the unsealed eight students only.
"""
from .explain import *
import json
def run(o):
    o.mkdir();b=o.parent
    tok=Tokenizer.from_file(str(TOK));db=rows(LAST/'score01/items.jsonl')
    z=read(LAST/'trial01/result/done.json')['hashes']
    train={v['i']:v for v in rows(b/'fit01_in/train.jsonl')}
    receipts=rows(b/'review01/timeline.jsonl')
    cases=[x for x in receipts if x['slot'] or x['i']==196 and x['r']==2]
    assert len(cases)==4
    report=[]
    for x in cases:
        t=train[x['i']];pos=t['traces'][0];j=pos['j']
        r,=[v for v in db if v['i']==x['i'] and v['j']==j and v['use']]
        f=LAST/'trial01/result'/(r['arm']+'.jsonl')
        assert digest(f)==z[f.name]
        p,=[v for v in rows(f) if v['id']==t['id']]
        assert p['content']==r['text'] and p['prompt']==pos['source_prompt']
        neg,=[v for v in rows(b/'read01'/f"refresh_round{x['r']}.jsonl") if v['id']==t['id']]
        assert neg['content']==x['text'] and neg['prompt']==t['prompt']
        y=p['tokens'];u=neg['tokens']
        cut=len(pos['prefix'])+len(pos['step'])
        assert y[:cut]==pos['prefix']+pos['step']
        d=common(y,u)
        assert d<min(len(y),len(u)) and d==x['common']
        direct=x['slot'] and x['offset']<=d<x['offset']+x['n']
        row=dict(i=t['i'],rnd=x['r'],good_id=j,source=r['arm'],same_prompt=p['prompt']==neg['prompt'],
            same_opening=d>=len(pos['prefix']),at=d,condition=tok.decode(y[:d]),good_token=y[d],bad_token=u[d],
            good=tok.decode(y[d:d+1]),bad=tok.decode(u[d:d+1]),good_tail=tok.decode(y[d:d+16]),bad_tail=tok.decode(u[d:d+16]),
            direct_pos=len(pos['prefix'])<=d<cut,direct_neg=bool(direct),pair=bool(direct and d<cut),cut=cut,negative_start=x.get('offset'))
        print(row['i'],row['same_opening'],row['at'],row['good'],row['bad'],row['direct_pos'],row['direct_neg'],row['good_tail'],row['bad_tail'])
        add(o/'cases.jsonl',row);report.append(row)
    summary=dict(n=len(cases),both=sum(r['pair'] for r in report),after_valid_citation=sum(r['same_opening'] for r in report),
              same_source_prompt=sum(r['same_prompt'] for r in report),sha=digest(o/'cases.jsonl'))
    write(o/'report.json',summary);print(summary)
if __name__=='__main__':run(Path(sys.argv[1]))
