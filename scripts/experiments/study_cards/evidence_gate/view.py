from .panel import *
def run(out,full=None,factor=None):
    out.mkdir()
    assert verify(BASE/'compare01')['source']==sha(BASE/'fit01/result/done.json')
    raw=read(BASE/'compare01/paired.jsonl')
    src={'compare01':sha(BASE/'compare01/done.json')}
    def add(key,rows):
        for t in rows:
            z=raw[t['number']-1]
            assert z['q']==t['q'] and key not in z
            if 'id' in t:assert t.pop('id')==z['id']
            z[key]=t
    if full:
        p=BASE/full;v=load(p/'verified.json');assert v['ok']
        src[full]=sha(p/'verified.json')
        for n,k in [('paired','whole'),('matched','match')]:
            a=p/(n+'.jsonl')
            assert sha(a)==v['hashes'][a.name]
            add(k,read(a))
    if factor:
        p=BASE/factor
        assert verify(p)['api']==0
        src[factor]=sha(p/'done.json')
        add('factor',read(p/'paired.jsonl'))
    for x,y in zip(raw,read(BASE/'panel01/dev.jsonl'),strict=True):
        assert x.pop('id')==y['id']
        cur,c,tail=split(y)
        x.update(question=cur,tail=tail,hist=c[H])
    template=Path(__file__).with_name('review.html')
    html=template.read_text('utf8').replace('=DATA;','='+json.dumps(raw,ensure_ascii=False).replace('<','\\u003c')+';')
    f=out/'什么时候引用旧题.html'
    f.write_text(html,'utf8')
    save(out/'done.json',dict(source=src,template=sha(template),code=sha(Path(__file__)),api=0,hashes={f.name:sha(f)}))
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
