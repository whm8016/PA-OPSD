"""Independent accounting for unequal intervention exposure and matched prefix reach."""
from .trace import *
from .study import paired
import statistics

def first(o,src,stage):
    b=o.parent;ts=cohort()[1]
    assert read(b/src/'summary.json')['sha']==digest(b/src/'full.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'full.jsonl')}
    re=read(b/stage/'events.json')
    changes={x['i'] for x in re['initial'] if x['changed']}
    sets={'both':changes,'only_pooled':{t['i'] for t in ts}-changes}
    assert len(changes)==13 and len(re['pooled'])==31 and all(x['changed'] for x in re['pooled'])
    o.mkdir();res={}
    for name,ids in sets.items():
        res[name]={}
        for k in ('initial','pooled','plain'):
            xs=[by[i,k] for i in ids]
            res[name][k]=dict(n=len(ids),**{f:sum(x[f] for x in xs) for f in ['pass','math','assume','direct','history']})
        for i in sorted(ids):
            v={k:by[i,k] for k in ('plain','pooled','initial')}
            assert (v['plain']['key']!=v['initial']['key'])==(i in changes)
            add(o/'by_student.jsonl',dict(i=i,subset=name,**v))
    costs={k:statistics.median(x['probability'] for x in vs) for k,vs in re.items() if vs}
    write(o/'groups.json',dict(subsets=res,median=costs))
    print(res,costs)
def second(o,stage,src):
    b=o.parent
    d=b/stage
    assert read(b/src/'summary.json')['sha']==digest(b/src/'full.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'full.jsonl')}
    conditional=read(d/'conditional.json')
    o.mkdir()
    # Separate forced-prefix probability from actual generation with a shorter first sentence.
    tok=Tokenizer.from_file(str(TOK));ts=cohort()[1];res={}
    for name in ['parent','live2','fixed2','once2','perm2']:
        if name=='parent':items=rows(b/'fit01/result/plain.jsonl')
        else:items=rows(b/(stage.removeprefix('audit_'))/f'result/{name}.jsonl')
        zs=[]
        for x,t in zip(items,ts,strict=True):
            assert x['id']==t['id']
            ids=x['tokens'];q,good,bad=facts(t)
            n=next((i for i in range(1,min(len(ids),36)) if eligible(tok.decode(ids[:i],skip_special_tokens=False),good,bad)),None)
            full=tok.decode(ids[n:]) if n else ''
            rec=dict(i=t['i'],model=name,opening=bool(n),greeting=x['content'].startswith('小同学'),first=full.startswith('在'),
                stem=full.startswith('在那道题里，'),personal=full.startswith('在那道题里，你'),actual=full[:12])
            zs.append(rec);add(o/'items.jsonl',rec)
        res[name]={k:sum(x[k] for x in zs) for k in ('opening','greeting','first','stem','personal')}
        res[name]['exact']=conditional['follow'][name]['reachable']
        print(name,res[name])
    write(o/'actual.json',res)
if __name__=='__main__':{'first':first,'second':second}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
