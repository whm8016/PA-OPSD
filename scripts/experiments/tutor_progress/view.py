"""Standalone time evidence viewer. No network or student IDs in the display."""
import json,sys
from pathlib import Path
from ..tutor_repair.task import q,read,rows,split,date,H,write,digest
from .claims import OLD
def run(root,out):
    out.mkdir()
    assert read(root/'verify01/proof.json')['initial']
    records=[]
    cases=rows(OLD/'cross01/original.jsonl')
    for v,b in zip(rows(root/'scope01/all.jsonl'),rows(root/'skill01/live.jsonl'),strict=True):
        assert v['row']==b['row']
        if not v['arms']['none']['metric']['remote'] and not b['changes']:continue
        cur,c,_=split(cases[v['i']-1])
        ids={k['k'] for e in v['events'] for k in e['refs']}
        links=[dict(id=q(t),when=date(t),text=t) for t in c[H] if q(t) in ids]
        times=[z['age'] for s in v['events'] for z in s['refs'] if z['age'] is not None]
        records.append(dict(row=v['row'],i=v['i'],q=q(cur),time=date(cur),cur=cur,evidence=links,
            old=v['body'],new=b['text'],grade=v['history_original'],far=max(times or [0]),
            changed=bool(b['changes']),all=v['arms']['all']['text'],alt=v['arms']['joined']['text']))
    assert len(records)==278 and sum(r['far']>168 and (r['grade'] or 0)>=4 for r in records)==35
    records.sort(key=lambda r:(r['row']!=837,-r['far'],r['row']))
    template=Path(__file__).with_name('inspect.html').read_text('utf8')
    body=template.replace('/*EVIDENCE*/',json.dumps(records,ensure_ascii=False).replace('<',r'\\u003c'))
    path=out/'时间词逐句核查.html'
    with path.open('x',encoding='utf8') as f:f.write(body)
    write(out/'summary.json',dict(n=len(records),sha=digest(path)))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
