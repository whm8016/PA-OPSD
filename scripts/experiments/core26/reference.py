"""Compare direct supervision on historical mentions with earlier masked context.
Manually read all active fragments. This is a descriptive audit, not model input.
"""
from . import R,S,rows,read,dump,lines,sha,engine,encode,EOS
from .plan import AUD,DATA,SPECS,verify
from .prior import SECOND
from .learn import target
import sys,math

# One-based reviewer positions. Two distinct tasks can share the same theorem.
MENTION={
    38:('你之前接触过等腰三角形角度计算',('4143','4144'),None),
    39:('你没答对那道两人分7根冰糕的题',('2269',),'错误'),
    78:('你答对过把12盒牛奶装进两个相同袋子的题',('423',),'正确'),
    80:('你没答对那道求等边三角形内角的题',('2196',),'错误')
}
EARLIER={24:'你之前做对的',32:'刚才那道',45:'你之前在',58:'刚才你在',
         72:'刚才那道',86:'刚才那道',92:'你之前做对的',125:'你之前做对的'}
RULE=R/'旧题监督约定.md'
def labels(x,f):
    i=x['row'];c=x['first'];e=x['evidence']
    full=bool(e);fragment=i in MENTION
    if fragment:
        text,ids,state=MENTION[i]
        assert c['first'].startswith(text)
        selected=[a for a in e if a['q'] in ids]
        assert set(ids)=={a['q'] for a in selected}
        if state:assert all(a['result']==state for a in selected)
    if c:
        assert c['kind']==f['kind']!='X'
        if i in EARLIER:assert EARLIER[i] in c['pre']
        else:assert c['pre'] in ('小同学，','小同学，别被这道题绕晕了！')
    else:assert not fragment and i not in EARLIER and f['kind']=='X'
    a,ka=target(f,'full');b,kb=target(f,'first')
    q=len(kb)-sum(kb)
    assert a==encode(x['demo'])+[EOS] and all(ka)
    direct=c['first'] if c else x['demo']
    assert engine().decode(b[q:],skip_special_tokens=True)==direct
    assert bool(c)==bool(q) and not any(kb[:q])
    return dict(row=i,kind=f['kind'],active=bool(c),full=full,first=fragment if c else full,
        old_context=i in EARLIER,concrete_outcome=bool(fragment and MENTION[i][2]),
        full_evidence=[v['q'] for v in e],first_evidence=list(MENTION[i][1]) if fragment else ([] if c else [v['q'] for v in e]),
        text=x['demo'],target=direct,context=c['pre'] if c else '',quote=MENTION[i][0] if fragment else '',
        first_token_direct=bool(kb[0]),full_len=sum(ka),first_len=sum(kb),masked=q,
        full_open=x['demo'].startswith('你做对过'),first_open=not q and direct.startswith('你做对过'))
def scan(tag):
    assert R==SECOND;verify()
    out=R/tag;out.mkdir()
    scripts=rows(AUD/'materials.jsonl');fit=rows(DATA/'fit.jsonl')
    assert [x['id'] for x in scripts]==[x['id'] for x in fit] and len(fit)==128
    trace=[labels(t,x) for t,x in zip(scripts,fit,strict=True)]
    summary={}
    for scope,kinds in [('all','XHME'),('fallback','X'),('active','HME'),('history','H'),('math','M'),('figure','E')]:
        group=[x for x in trace if x['kind'] in kinds]
        d={k:sum(int(x[k]) for x in group) for k in ('full','first','old_context','first_token_direct',
                    'full_len','first_len','masked','full_open','first_open','concrete_outcome')}
        d.update(n=len(group),dropped=[x['row'] for x in group if x['full'] and not x['first']],
           gained=[x['row'] for x in group if not x['full'] and x['first']])
        summary[scope]=d
    assert [v['row'] for v in trace if v['active'] and v['first']]==sorted(MENTION)
    assert [v['row'] for v in trace if v['old_context']]==sorted(EARLIER)
    assert sum(y['full'] for y in trace)==104 and summary['history']['full']==19
    assert summary['all']['full_len']==10139 and summary['all']['first_len']==8739 and summary['all']['masked']==589
    lines(out/'rows.jsonl',trace)
    dump(out/'verified.json',dict(design=sha(RULE),plan=sha(R/'plan.json'),material=sha(AUD/'materials.jsonl'),
        script=sha(__file__),summary=summary,rows=sha(out/'rows.jsonl'),api=0))
    print([(k,v['full'],v['first'],v['old_context']) for k,v in summary.items()])
def confirm(before,tag):
    verify()
    d=R/before
    proof=read(d/'verified.json')
    assert proof['material']==sha(AUD/'materials.jsonl') and proof['script']==sha(__file__)
    assert proof['rows']==sha(d/'rows.jsonl') and proof['design']==sha(RULE)
    obs=rows(d/'rows.jsonl')
    receipt=read(R/'full_check01/verified.json');seen={}
    assert receipt['matched']==128
    for k,(method,kl,feedback) in SPECS.items():
        if k in ('raw','b0'):continue
        p=R/receipt['runs'][k]
        assert sha(p/'verified.json')==receipt['artifacts'][k]
        f=p/'result/rollouts.jsonl'
        assert sha(f)==read(p/'verified.json')['artifacts']['rollouts.jsonl']
        ref=first=ctx=0
        for x,v in zip(obs,rows(f),strict=True):
            assert v['i']+1==x['row'] and v['kind']==x['kind']
            use=method=='first';n=x['masked'] if use else 0
            text=x['target' if use else 'text']
            assert engine().decode(v['gold'][n:],skip_special_tokens=True)==text
            assert v['ce_gradient'][:n]==[0.]*n and all(v['keep'][n:]) and not any(v['keep'][:n])
            assert max(v['ce_gradient'][n:])>0 and all(math.isfinite(z) for z in v['ce_gradient'])
            assert v['extra']==(feedback and x['active'])
            first+=int(v['keep'][0])
            ref+=int(x[method]);ctx+=int(use and x['old_context'])
        seen[k]=dict(mentions=ref,masked_context=ctx,opening_direct=first)
    out=R/tag;out.mkdir()
    dump(out/'verified.json',dict(data=sha(d/'verified.json'),runs=sha(R/'full_check01/verified.json'),
        source=sha(__file__),groups=seen,api=0))
    print(seen)
if __name__=='__main__':{'scan':scan,'confirm':confirm}[sys.argv[1]](*sys.argv[2:])
