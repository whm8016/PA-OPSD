"""Self-contained local reading page with verbatim event and response text."""
from .pack import *
import json
from pathlib import Path
ARMS=dict(uniform='联合 42',sft420='继续 SFT 42',joint314='联合 314',sft314='继续 SFT 314',
    repair='修订示范',paired='换序示范',teacher='教师对照',evidence='证据监督',repeat='重复原卡',
    swap='定点换序',aug314='随机换序 SFT 314',consistent314='一致性 314')
PAIRS=[['sft420','uniform'],['sft314','joint314'],['repeat','swap'],['teacher','evidence'],['aug314','consistent314'],['repair','paired']]
def run(out):
    out.mkdir()
    src=BASE/'timeaudit02'
    assert verify(src)['n']==1680
    data=read(src/'all.jsonl')
    rows=[]
    for t in data:
        item=dict(j=t['j'],current=t['current'],q=t['q'])
        for a in ARMS:
            v=t[a]
            item[a]={k:v[k] for k in ('first','hit','tied','full','just','stale','text','latest')}
            assert bool(v['latest'])==(v['full'] is not None)
        rows.append(item)
    path=Path(__file__).with_name('template.html')
    bundle=json.dumps([rows,ARMS,PAIRS],ensure_ascii=False).replace('<','\\u003c')
    f=out/'引用与时间.html'
    f.write_text(path.read_text('utf8').replace('DATA_HERE',bundle),'utf8')
    assert f.read_text('utf8').count('<script>')==1
    save(out/'done.json',dict(source=sha(src/'done.json'),template=sha(path),entry=sha(Path(__file__)),
          n=len(rows),hashes={f.name:sha(f)}))
if __name__=='__main__':run(BASE/sys.argv[1])
