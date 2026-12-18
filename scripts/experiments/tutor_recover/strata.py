"""Exploratory applicability based on input only. Does not change the gate."""
from .study import panel24,read,rows,write,add,digest,Path,sys,facts,elements,re

def run(o,src):
    d=o.parent/src;scope=o.parent/'适用范围.md'
    assert read(d/'summary.json')['sha']==digest(d/'full.jsonl')
    people={t['i']:t for t in panel24()}
    direct={int(i):q for i,q in re.findall(r'^\| (\d+) \| (\d+) \|',scope.read_text('utf8'),re.M)}
    assert len(direct)==11 and all(q in facts(people[i])[1] for i,q in direct.items())
    other={296,237,101,74,105,392}
    sets=dict(direct=set(direct),distant=other,border=people.keys()-direct.keys()-other)
    assert set().union(*sets.values())==people.keys() and sum(map(len,sets.values()))==24
    items=rows(d/'full.jsonl');res={}
    o.mkdir()
    for k,ids in sets.items():
        res[k]={}
        for name in sorted({x['name'] for x in items}):
            sub=[x for x in items if x['i'] in ids and x['name']==name]
            assert len(sub)==len(ids)
            v=res[k][name]=dict(n=len(ids),**{f:sum(x[f] for x in sub) for f in 'target ok history math assume direct unclear'.split()})
            v['matched']=sum(x['target'] and direct.get(x['i']) in x['link'] for x in sub)
            v['ids']=sorted(x['i'] for x in sub if x['target'])
            print(k,name,v['target'],v['ok'],v['matched'])
    for x in sorted(items,key=lambda x:(x['i'],x['name'])):
        if x['target']:
            t=people[x['i']]
            add(o/'positive.jsonl',dict(**x,context=elements(t),anticipated=direct.get(x['i'])))
    write(o/'result.json',dict(input=digest(d/'full.jsonl'),scope=digest(scope),table=res))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
