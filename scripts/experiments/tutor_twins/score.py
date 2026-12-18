"""Only answers acknowledging the designated, evidenced relation can support the paired skill."""
from .panel import *
from .audit import overlap
from ..tutor_admit.assess import labels,stats
from ..tutor_repair.task import REF
from collections import Counter
def explicit(text,h,right):
    for sent in re.split(r'[。！？；\n]',text):
        if set(REF.findall(sent))!={h}:continue
        wrong=re.search(r'(没(?:有)?(?:做|答)对|(?:做|答|回答|作答)(?:错|错误|不对)|不正确)',sent)
        good=re.search(r'(?:做对|答对|回答正确|作答正确|做正确|做得对|答得对)',sent)
        if (right and good and not wrong) or (not right and wrong):return True
    return False
def summary(vs):
    groups={}
    for k in ARMS:
        a=[x for x in vs if x['name']==k]
        flags={}
        for x in a:
            assert x['i'] not in flags.setdefault(x['anchor'],{})
            flags[x['anchor']][x['i']]=x['target']
        assert all(len(v)==2 for v in flags.values())
        js={h:int(all(v.values())) for h,v in flags.items()}
        z={s:sum(x[s] for x in a) for s in ['target','explicit','ok','use','math','assume','history','direct','no_step','limit','outside','unclear']}
        groups[k]=dict(n=len(a),pairs=len(js),**z,both=sum(js.values()),one=sum(sum(v.values())==1 for v in flags.values()),success=js)
    return groups
def gate(gs,vs):
    checks={}
    a=gs['pair'];ps=[x for x in vs if x['name']=='pair']
    for k in ['single','shuffle','anchor']:
        b=gs[k]
        assert a['n']==b['n']==24 and a['pairs']==b['pairs']==12
        cs={x['i']:x for x in vs if x['name']==k}
        leaks=[x['i'] for x in ps if x['direct'] and not cs[x['i']]['direct']]
        diff={h:v-b['success'][h] for h,v in a['success'].items()}
        tests=dict(complete=a['unclear']==b['unclear']==0,joint=a['both']-b['both']>=2,
            no_new_direct=not leaks,ok=a['ok']>=b['ok'],**{f:a[f]<=b[f] for f in ('history','math','direct','assume')})
        checks[k]=dict(tests=tests,new_leaks=leaks,win=[h for h,v in diff.items() if v==1],lose=[h for h,v in diff.items() if v==-1])
    return dict(comparisons=checks,passed=all(all(u['tests'].values()) for u in checks.values()))
def run(o,stage,dk):
    b=o.parent;ts=group()[1]
    assert rows(b/stage/'people.jsonl')==ts
    by=labels(o,stage,dk);assert len(by)==120
    meta=overlap(ts,shuffled(ts));assert meta==rows(b/'inputs01/overlap.jsonl')
    src=read(b/stage/'origin.json')
    proof=read(b/src['read']/'done.json')
    assert src['sha']==digest(b/src['read']/'done.json')
    for k in ARMS:
        f=b/src['read']/(k+'.jsonl')
        assert proof['sha'][f.name]==digest(f)
        for t,x,v in zip(ts,rows(f),meta,strict=True):
            w=by[t['i'],k];h=v['anchor']
            assert x['id']==t['id'] and w['text']==x['content'] and w['q']==v['current']
            assert h in facts(t)[1]|facts(t)[2]
            ok=explicit(x['content'],h,h in facts(t)[1])
            w.update(anchor=h,clean=v['clean'],explicit=ok,target=bool(ok and w['ok'] and h in w['link']))
            add(o/'all.jsonl',w)
    vs=list(by.values());gs=summary(vs);checks=gate(gs,vs)
    z=dict(arms=gs,gate=checks,clean=summary([x for x in vs if x['clean']]),sha=digest(o/'all.jsonl'))
    write(o/'summary.json',z)
    for k,v in gs.items():print(k,{n:m for n,m in v.items() if n!='success'})
    print(checks)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
