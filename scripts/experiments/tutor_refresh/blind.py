from .plan import *
import hashlib
def run(o,stage):
    b=o.parent;o.mkdir()
    d=b/('audit_'+stage)
    a=read(d/'passed.json')
    assert a['raw']==digest(d/'raw.jsonl') and a['passed'] and stage=='fit01'
    data=rows(d/'raw.jsonl')
    assert len(data)==289
    manifest={};mapping=[]
    for typ in ('dev','extra','train'):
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
    old=rows(A/'score01/items.jsonl')
    assert digest(A/'score01/items.jsonl')==read(A/'score01/results.json')['hashes'][1]
    seen={}
    for x in old:
        k=(x['i'],x['typ'],x['text'])
        v=[x['code'],x['reason']]
        assert seen.setdefault(k,v)==v
    reuse={};new=[]
    for v in out:
        k=(v['i'],v['typ'],v['text'])
        if k in seen:reuse[str(v['j'])]=seen[k]
        else:new.append(v);add(o/'pending.jsonl',v)
    write(o/'reuse.json',reuse)
    print('old',len(reuse),'remaining',len(new))
    nu=sum(z['typ']=='dev' for z in out)
    print('dev',nu,'all',len(out))
    write(o/'receipt.json',dict(dev=nu,n=len(out),raw=a['raw'],hashes={f.name:digest(f) for f in o.iterdir()}))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
