"""Create a self-contained review page without account IDs or external resources."""
import sys,json
from pathlib import Path
from ..tutor_repair.task import rows,split,H,q
def main(o,dest):
    records=rows(o/'free01/responses.jsonl')
    panels=rows(o/'cross01/original.jsonl')
    refs=rows(o.parent/'tutor_repair_20261216_r1/roles02/dev.jsonl')
    data=[]
    codes={(x['arm'],x['i']):x['label'] for x in rows(o/'manual02/evidence.jsonl')}
    for item,card,ref in zip(records,panels,refs,strict=True):
        assert item['id']==card['id']==ref['id']
        cur,h,_=split(card)
        old=[x['ref'] for x in ref['references'] if x['kind']=='wrong' and x['ref'] in item['refs']]
        compare={k:dict(body=item[k]['text'],cap=item[k]['metrics']['cap'],review=codes.get((k,item['i'])),
                       alert=item[k]['metrics']['praised_wrong']) for k in ['start','live','fixed','ce','random']}
        data.append(dict(i=item['i'],cur=cur,q=q(cur),diagnosis=card['prediction'],old=old,
                         prior=h[H],ref=ref['text'],models=compare))
    assert len(data)==140 and sum(bool(x['old']) for x in data)==6
    content=Path(__file__).with_name('free_view.html').read_text('utf8')
    with dest.open('x',encoding='utf8') as f:
        f.write(content.replace('/*RECORDS*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
