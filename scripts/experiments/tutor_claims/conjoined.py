"""Exploratory train-only availability audit for praise spanning two exercise IDs."""
from pathlib import Path
import re,sys
from ..tutor_repair.task import rows,write,add,digest,q,date,split,H
from ..study_cards.classifier_content import unpack
from .precheck import tokenizer,ids
pair=re.compile(r'\[(\d+)\](?:题|这题|那题)?[ \t]*(?:和|与|以及|、|还有|及|，)[ \t]*(?:第)?\[(\d+)\]')
def run(o,out):
    out.mkdir()
    root=o.parent
    g=root/'grounded_opd_bupt_20261215_r1'
    cards={c['id']:c for c in rows(g/'panel01/train.jsonl')}
    raw={c['sample_id']:unpack(c) for c in rows(root/'gold_evidence_first/inputs_v1/sft_legacy.jsonl')}
    assert cards.keys()==raw.keys() and len(raw)==420
    tok=tokenizer()
    prompts={key:ids(tok,c['public']) for key,c in cards.items()}
    paths=[]
    for folder,names in [('evidence_align_20261216_r1',['paired','repair']),
        (g.name,['route','uniform']),('grounded_replication_20261216_r1',['joint2718','joint314','nodemo42']),
        ('grounded_replication_20261216_r2',['fixed42']),('next_step_20261216_r1',['math'])]:
        paths.extend(root/folder/k/'rollouts.jsonl' for k in names)
    seen=set()
    mixed=set()
    count=0
    for p in paths:
        items=rows(p)
        assert len(items)==420 and {x['id'] for x in items}==raw.keys()
        for t in items:
            key=t['id']
            assert prompts[key]==t['prompt']
            assert tok.decode(t['tokens'],skip_special_tokens=False)==t['response']
            body=tok.decode(t['tokens'],skip_special_tokens=True)
            if (key,body) in seen:continue
            seen.add((key,body))
            cur,h=raw[key]
            c,v,_=split(cards[key])
            assert cur==c and len(h)==199
            for m in pair.finditer(body):
                if m[1]==m[2] or q(cur) in m.groups():continue
                hist=[]
                for u in m.groups():
                    found=[r for r in h if q(r)==u]
                    if len(found)==1 and date(found[0])<date(cur) and found[0] in v[H]:hist.append(found[0])
                if len(hist)!=2:continue
                count+=1
                diff=hist[0][-2:]!=hist[1][-2:]
                if diff:mixed.add(key)
                add(out/'pairs.jsonl',dict(id=key,source=str(p.relative_to(root)),old=hist,mixed=diff,
                    excerpt=body[max(0,m.start()-25):m.end()+28],body=body))
    summary=dict(n=len(paths)*420,unique=len(seen),pairs=count,students_mixed=len(mixed),files={str(p.relative_to(root)):digest(p) for p in paths})
    write(out/'summary.json',summary)
    print(summary['n'],len(seen),count,len(mixed))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
