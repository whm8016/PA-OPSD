"""Show the conserved quantity separately from the older full-draft A/M judgments."""
from .paths import *
def run(o,mode):
    o.mkdir()
    b=o.parent
    seq=['parent','short_full','short_omit149','full']+['omit'+str(i) for i in read(b/'drop01_in/manifest.json')['arms'][1:]]
    rs=rows(b/'impact02/labeled.jsonl')
    rs+=[dict(r,name='short_'+r['name']) for r in rows(b/'audit_short01/generated.jsonl')]
    pairs={(r['name'],r['i']):r['text'] for r in rs if r['i'] in (110,149)}
    assert len(pairs)==24
    docs=list(dict.fromkeys(pairs[k,i] for k in seq for i in (110,149)))
    if mode=='review':
        for j,d in enumerate(docs,1):
            add(o/'cases.jsonl',dict(j=j,text=d))
            print(j,d)
        return
    assert mode=='score'
    m={}
    for j,(line,d,r) in enumerate(zip((b/'总量标签.txt').read_text('utf8').splitlines(),docs,rows(b/'math01/cases.jsonl'),strict=True),1):
        idx,total,ratio,note=line.split(' ',3)
        assert r['text']==d and int(idx)==j==r['j'] and note
        assert total in ['32','28','36','未明','其他错'] and ratio in ['正确','反向','未明','其他错']
        m[d]=[total,ratio,note]
    result={}
    for k in seq:
        result[k]={str(i):m[pairs[k,i]] for i in (110,149)}
        print(k,*[result[k][str(i)][:2] for i in (110,149)])
        for i in (110,149):
            add(o/'evidence.jsonl',dict(tag=k,i=i,text=pairs[k,i],score=m[pairs[k,i]]))
    write(o/'总量复核.json',result)
    write(o/'config.json',dict(entry=digest(__file__),labels=digest(b/'总量标签.txt'),n=len(docs)))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
