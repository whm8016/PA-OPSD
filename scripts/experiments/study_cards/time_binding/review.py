"""Build a local, self-contained comparison with public cards and four views."""
from .compare import *
def run(out,src):
    out.mkdir()
    verify(src)
    page=Path(__file__).with_name('review.html')
    orig=read(BASE/'panel01/dev.jsonl')
    dev=read(src/'dev.jsonl')
    paired=read(src/'paired.jsonl')
    for x,y in zip(orig,dev,strict=True):
        cur,c,tail=split(x)
        assert x['id']==y.pop('id')
        y.update(current=cur,history=c[H],prediction=tail)
    for row in paired:assert row.pop('id')==orig[row['number']-1]['id']
    data=json.dumps([dev,paired],ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    html=page.read_text('utf8').replace('/*DATA*/',data)
    path=out/'时间与题号.html'
    path.write_text(html,'utf8')
    save(out/'done.json',dict(template=sha(page),code=sha(Path(__file__)),source=sha(src/'done.json'),hashes={path.name:sha(path)}))
if __name__=='__main__':run(BASE/sys.argv[1],BASE/sys.argv[2])
