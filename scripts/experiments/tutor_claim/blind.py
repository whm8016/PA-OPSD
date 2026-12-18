from .build import *
import hashlib
def run(o,stage):
    b=o.parent;o.mkdir()
    d=b/('audit_'+stage)
    a=read(d/'passed.json')
    assert a['raw']==digest(d/'raw.jsonl') and a['passed'] and not a['short']
    data=rows(d/'raw.jsonl')
    assert len(data)==152
    manifest={};mapping=[]
    for typ in ('dev','train'):
        for t in rows(b/(stage+'_in')/(typ+'.jsonl')):
            add(o/'people.jsonl',dict(i=t['i'],typ=typ,public=t['public'],id=t['id']))
    for x in data:
        k=hashlib.sha256((x['typ']+'|'+str(x['i'])+'|'+x['text']).encode()).hexdigest()
        manifest[k]=dict(typ=x['typ'],i=x['i'],text=x['text'],key=k)
        mapping.append(dict(key=k,**{a:v for a,v in x.items() if a!='text'}))
    out=list(manifest.values())
    random.Random(1217).shuffle(out);out.sort(key=lambda z:(z['typ'],z['i']))
    for j,t in enumerate(out,1):
        t['j']=j;add(o/'blind.jsonl',t)
    for x in mapping:add(o/'links.jsonl',dict(x,j=manifest[x['key']]['j']))
    nu=sum(z['typ']=='dev' for z in out)
    print('dev',nu,'all',len(out))
    write(o/'receipt.json',dict(dev=nu,n=len(out),raw=a['raw'],hashes={f.name:digest(f) for f in o.iterdir()}))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
