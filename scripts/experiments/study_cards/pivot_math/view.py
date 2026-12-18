"""Local, self-contained review of all public drafts and matched transitions."""
from .compare import *
from html import escape
import json
def run(out):
    out.mkdir()
    root=BASE/'overall01'
    assert read(root/'done.json')['hashes']['combined.jsonl']==sha(root/'combined.jsonl')
    marked={x['number']:x for x in rows(root/'combined.jsonl')}
    seen={x['id'] for x in rows(BASE/'overlap01/overlap.jsonl') if x['current'] or x['text']}
    data=[]
    for raw,y in zip(rows(BASE/'compare01/paired.jsonl'),rows(BASE/'panel01/dev.jsonl'),strict=True):
        x=marked.get(raw['number'],raw)
        assert x['id']==y['id']
        t,c,p=split(y)
        data.append(dict(num=x['number'],question=t,history=c[H],q=x['q'],overlap=x['id'] in seen,
            old=x['review'],answers=[{k:x[a].get(k) for k in ('text','refs','mark','safe','cap','note')} for a in ARMS]))
    template=Path(__file__).with_name('review.html')
    html=template.read_text('utf8').replace('/*ROWS*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
    dest=out/'数学纠错得失.html'
    dest.write_text(html,'utf8')
    assert len(data)==140 and len(marked)==86
    print(len(data),sha(dest))
    save(out/'done.json',dict(source=sha(root/'done.json'),entry=sha(__file__),layout=sha(template),sha=sha(dest),api=0))
if __name__=='__main__':run(BASE/sys.argv[1])
