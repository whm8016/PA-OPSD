"""Local-only comparison without additional inference."""
from .compare import *
import json
def run(out):
    out.mkdir()
    root=BASE/'results01'
    checked(root)
    data=[]
    for x,y in zip(rows(root/'paired.jsonl'),rows(BASE/'panel01/dev.jsonl'),strict=True):
        assert x['id']==y['id']
        t,c,p=split(y)
        data.append(dict(num=x['number'],question=t,history=c[H],q=x['q'],overlap=x['overlap'],near=x['near'],
            answers=[{'mark':x[a]['code'],**{k:x[a].get(k) for k in ('text','refs','safe','cap','note')}} for a in ARMS]))
    template=Path(__file__).with_name('review.html')
    html=template.read_text('utf8').replace('/*ROWS*/',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
    dest=out/'纠错与保留.html'
    dest.write_text(html,'utf8')
    assert len(data)==140 and sum(bool(d['answers'][0]['mark']) for d in data)==86
    print(len(data),digest(dest))
    write(out/'done.json',dict(source=digest(root/'done.json'),entry=digest(__file__),layout=digest(template),sha=digest(dest),api=0))
if __name__=='__main__':run(BASE/sys.argv[1])
