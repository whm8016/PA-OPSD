"""Only a sealed manual blind sheet and the predeclared comparison are used."""
from .audit import *
import math,statistics,re
from collections import defaultdict
def exact(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n)
def grade(code):
    assert re.fullmatch('[OXMAHUD?]+[+]?',code)
    v=code.rstrip('+')
    if 'O' in v:assert v=='O'
    assert len(set(v))==len(v) and (not code.endswith('+') or v=='O')
    return dict(ok=v=='O',valid=v in ['O','X'],use=code.endswith('+'),math='M' in v,history='H' in v,assume='A' in v,no_step='U' in v,direct='D' in v,unclear='?' in v,missing='X' in v)
def gate(result,margin):
    base=result['split']
    req={}
    for tag in ['plain','rule','both']:
        x=result[tag]
        req[tag]=dict(gain=base['ok']-x['ok']>=margin,math=base['math']<=x['math'],use=base['use']>=x['use'])
    return dict(tests=req,passed=all(all(z.values()) for z in req.values()))
def summarize(xs):
    out={}
    match={x['i']:x for x in xs if x['arm']=='split'}
    for tag in ARMS:
        arm=[x for x in xs if x['arm']==tag]
        assert len(arm)==len(match)==len({x['q'] for x in arm})
        gains=[x['i'] for x in arm if not x['ok'] and match[x['i']]['ok']]
        lost=[x['i'] for x in arm if x['ok'] and not match[x['i']]['ok']]
        out[tag]=dict(n=len(arm),**{k:sum(v[k] for v in arm) for k in [*grade('O'),'template','limit']},
            split_gain=gains,split_loss=lost,exact=exact(len(gains),len(lost)))
    return out
def run(o,stage):
    o.mkdir();b=o.parent;d=b/stage
    check=read(d/'passed.json');assert check['passed'] and check['n']==216
    for k in ['blind','links']:assert digest(d/(k+'.jsonl'))==check[k]
    marks=read(b/'lesson_marks.json')
    text={str(t['j']):t for t in rows(d/'blind.jsonl')}
    assert set(text)==set(marks)
    z=[]
    for x in rows(d/'links.jsonl'):
        j=str(x['j']);u=text[j];code,reason=marks[j]
        assert x['i']==u['i'] and x['key']==u['key'] and reason
        t=dict(x,text=u['text'],code=code,reason=reason,**grade(code))
        z.append(t);add(o/'items.jsonl',t)
    assert len(z)==216 and len(set((t['arm'],t['i']) for t in z))==216
    summary={}
    for name,xs in [('screen',[x for x in z if x['group']=='screen']),('confirm',[x for x in z if x['group']=='confirm']),('all',z),
                    ('unmatched',[x for x in z if not x['fit_seen']]),('text',[x for x in z if x['alltext']])]:
        part=summarize(xs);summary[name]=part
        print(name,[(a,v['ok'],v['use'],v['math']) for a,v in part.items()])
    tests={k:gate(summary[k],m) for k,m in [('screen',3),('confirm',1)]}
    outcome=all(v['passed'] for v in tests.values())
    write(o/'results.json',dict(cells=summary,tests=tests,eligible=outcome,code=digest(__file__),marks=digest(b/'lesson_marks.json'),extra={k:statistics.mean(v) for k,v in check['length'].items()}))
    print('eligible',outcome)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
