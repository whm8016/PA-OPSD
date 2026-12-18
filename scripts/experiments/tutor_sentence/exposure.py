"""Post-hoc comparison by earlier model exposure. Restrict conclusions to known live1–3 inputs."""
from .panel import *
def run(o):
    o.mkdir();b=o.parent
    fit=PRE/'fit01/result';p=PRE/'panel01'
    assert digest(p/'train.jsonl')==read(p/'manifest.json')['files']['train.jsonl']
    train=rows(p/'train.jsonl')
    old=[]
    for n in range(1,4):
        f=fit/f'live{n}_examples.json'
        assert digest(f)==read(fit/'done.json')['hashes'][f.name]
        for x in read(f):
            t=train[x['i']-1]
            assert t['prompt']==x['prompt'] and t['id']==x['id']
            old.extend((n,t['i'],j,e) for j,e in enumerate(elements(t)))
    hold=rows(b/'panel01/reserve.jsonl')
    out={};main=rows(b/'test01_score/audit.jsonl')+rows(b/'extra01_score/audit.jsonl')
    extra=rows(b/'second01/paired.jsonl')
    for t in hold:
        q0=elements(t)[0]
        matched=[dict(generation=n,i=i,position=j,q=q(e)) for n,i,j,e in old if hits(q0,exposed([e]))]
        a={x['name']:int(x['linked']) for x in main if x['i']==t['i']}
        c={x['k']:int(x['review']=='O+') for x in extra if x['i']==t['i']}
        assert len(a)==len(c)==5
        add(o/'cases.jsonl',dict(i=t['i'],q=q(q0),prior=matched,dk=a,review=c))
        k='encountered' if matched else 'other'
        s=out.setdefault(k,dict(n=0,dk={x:0 for x in a},check={x:0 for x in c}))
        s['n']+=1
        for name in a:s['dk'][name]+=a[name];s['check'][name]+=c[name]
    write(o/'summary.json',out);print(out)
if __name__=='__main__':run(Path(sys.argv[1]))
