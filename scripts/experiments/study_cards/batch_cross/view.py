"""Local, self-contained review of all public drafts and matched transitions."""
from .compare import *
from ...tutor_repair.task import H
import json
def run(out):
    out.mkdir()
    root=BASE/'results01'
    checked(root)
    checked(BASE/'verify01')
    cross={i for v in read(BASE/'verify01/stats.json')['opposite'].values() for i,c in v}
    seen={x['id'] for x in rows(PIV/'overlap01/overlap.jsonl') if x['current'] or x['text']}
    data=[]
    for x,y in zip(rows(root/'paired.jsonl'),rows(BASE/'panel01/dev.jsonl'),strict=True):
        assert x['id']==y['id']
        t,c,p=split(y)
        data.append(dict(num=x['number'],question=t,history=c[H],q=x['q'],overlap=x['id'] in seen,
            cross=x['number'] in cross,answers=[{'mark':x[a]['code'],**{k:x[a].get(k) for k in ('text','refs','safe','cap','note')}} for a in ARMS]))
    template=Path(__file__).with_name('review.html')
    html=template.read_text('utf8').replace('/*ROWS*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
    dest=out/'批量与纠错.html'
    dest.write_text(html,'utf8')
    assert len(data)==140 and sum(bool(d['answers'][0]['mark']) for d in data)==86
    print(len(data),digest(dest))
    write(out/'done.json',dict(source=digest(root/'done.json'),entry=digest(__file__),layout=digest(template),sha=digest(dest),api=0))
if __name__=='__main__':run(BASE/sys.argv[1])
