"""Build a standalone, evidence-linked review of all cached materials. No network."""
from . import *
from .plan import verify,DATA,AUD
from html import escape
import sys,json

def evidence(tag):
    plan=verify()
    revised='revision' in plan
    materials=rows(AUD/'materials.jsonl') if revised else []
    src=R/'probe01'
    assert sha(src/'summary.json')==read(src/'verified.json')['summary']
    dest=R/tag;dest.mkdir()
    items=[]
    for x,y,f,v,o,p in zip(rows(AUD/'audit.jsonl'),rows(DATA/'ledger.jsonl'),rows(DATA/'fit.jsonl'),
        rows(EXP/'audit01/read.jsonl'), rows(DK/'draft.jsonl'),rows(src/'rows.jsonl'),strict=True):
        i=x['i'];assert y['i']==p['i']==i and x['id']==p['id']==o['id']
        z=v['v'] or {}
        d={k:x[k] for k in ('i','qid','reason','review','raw_fix','located','first_review','first_decision','legacy')}
        d.update(problem=header(f).split('知识点:')[0].strip(),card=card(f)['可引用历史'],prediction=f['prediction'],
            demo=x['raw_demo'],source=y['origin'],target=y['text'],draft=o['content'],first=y['first'],
            fix=z.get('first',''),why=z.get('why',''),quote=z.get('quote',''),feedback=y['variant'],
            old=x['correction']['negative'] if x['correction'] else '',
            margin={k:round(w['margin'],4) for k,w in p['var'].items()} if p['changed'] else {})
        if revised:
            m=materials[i]
            assert m['i']==i and m['id']==x['id'] and m['demo']==y['text']
            assert (m['first'] or {}).get('first','')==y['first']
            d.update(changes=[{k:u[k] for k in ('field','old','reason')} for u in m['edits']],
                     events=[u['record'] for u in m['evidence']],row=i+1,
                     public=f['public'][-1]['content'],prep=y['excerpt'],pre=(x['correction'] or {}).get('pre',''),
                     masked=len((x['correction'] or {}).get('prefix',[])),
                     kept=y['first_tokens'] or y['full_tokens'])
        items.append(d)
    if revised:
        assert len(items)==128 and sum(bool(t['changes']) for t in items)==15
        assert sum(t['masked'] for t in items)==589 and sum(t['kept'] for t in items)==8739
    lines(dest/'逐题.jsonl',items)
    html=(S/'review.html').read_text('utf8')
    assert html.count('__DATA__')==1
    if not revised:
        html=html.replace('<option value="rev">复测时改过的 15 份</option>','')
    page=html.replace('__DATA__',json.dumps(items,ensure_ascii=False).replace('<',r'\u003c'))
    (dest/'128份材料核验.html').write_text(page,'utf8')
    dump(dest/'verified.json',dict(n=len(items),files={f.name:sha(f) for f in dest.iterdir()},api=0,
                source=sha(S/'review.html'),data=sha(DATA/'verified.json'),probe=sha(src/'summary.json')))
if __name__=='__main__':evidence(sys.argv[1])
