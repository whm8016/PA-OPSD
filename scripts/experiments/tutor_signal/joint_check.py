"""After seeing the marginal metrics, require math and grounded citation on the same reply."""
import sys,json,re
from pathlib import Path
from .score import rows,dump,write,digest,boot
def run(out):
    out.mkdir()
    src=out.parent/'pool01/panel.jsonl'
    data=rows(src)
    judged=[]
    for row in data:
        prompt=row['public'];q=row['q']
        notes=json.loads(prompt.split('\n学情记录\n')[1].splitlines()[0])['可引用历史']
        seen={s.splitlines()[0][1:-1] for s in notes}
        right={s.splitlines()[0][1:-1] for s in notes if s.endswith('结果: 正确')}
        bad={s.splitlines()[0][1:-1] for s in notes if not s.endswith('结果: 正确')}
        hits={}
        for k,x in row['candidates'].items():
            ids=set(re.findall(r'\[(\d+)\]',x['text']))-{q}
            assert int(bool(ids-seen))==x['outside']
            assert int(bool(ids) and ids<=right)==x['correct']
            hits[k]=int(x['tag']=='P' and bool(ids) and ids<=right-bad)
        masks={k:hits[v] for k,v in row['choice'].items() if not k.startswith('oracle')}
        judged.append(dict(i=row['i'],q=q,conflict=sorted(right&bad),success={**hits,**masks,'upper':max(hits.values())}))
    m={}
    for k in judged[0]['success']:
        delta=[r['success'][k]-r['success']['base'] for r in judged]
        m[k]=dict(total=sum(r['success'][k] for r in judged),up=delta.count(1),down=delta.count(-1),ci=boot([r['q'] for r in judged],delta))
        print(k,m[k])
    write(out/'people.jsonl',judged)
    dump(out/'results.json',dict(values=m,conflicts=sum(bool(x['conflict']) for x in judged),sha=digest(src),entry=digest(Path(__file__))))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
