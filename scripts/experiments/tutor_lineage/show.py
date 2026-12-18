"""Offline complete raw generations, one row per real student, no network dependencies."""
import json,sys
from pathlib import Path
from .evaluate import MODELS,rows,read,facts,split,q,H
def run(out):
    out.mkdir()
    o=out.parent;pa=o/'panel01'
    math={(x['arm'],x['i']):x for x in rows(o/'math01/scored.jsonl')}
    dev=rows(pa/'dev.jsonl')
    links=rows(pa/'dev_pairs.jsonl')
    records=[]
    for t in dev:
        current,card,tail=split(t)
        records.append(dict(i=t['i'],current=current,history=card[H],tail=tail,stats={k:v for k,v in card.items() if k!=H},
                     models={}))
    for m in MODELS:
        f=o/('capture01' if m=='parent' else 'fit01')/'result'
        gens=rows(f/(m+'_dev.jsonl'))
        claims=read(o/('eval01/'+m+'_claims.json'))
        for t,v,r,c in zip(dev,records,gens,claims,strict=True):
            assert t['id']==r['id']==c['id']
            note=math.get((m,v['i']))
            v['models'][m]=dict(text=r['content'],claim=c,math=note and note['label'],note=note and note['note'])
    pos=read(o/'order_eval01/results.json')
    items=dict(students=records,links=links,models=MODELS,order=pos,summary=read(o/'eval01/scores.json'))
    page=Path(__file__).with_name('show.html').read_text('utf8')
    assert page.count('DATA_SLOT')==1
    dest=out/'同题两人.html'
    dest.write_text(page.replace('DATA_SLOT',json.dumps(items,ensure_ascii=False).replace('<','\\u003c')),'utf8')
    body=dest.read_text('utf8').split('id="data">')[1].split('</script>')[0]
    assert json.loads(body)==items
    print(dest,dest.stat().st_size)
if __name__=='__main__':run(Path(sys.argv[1]))
