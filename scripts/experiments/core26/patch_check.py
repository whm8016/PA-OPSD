"""Locate the corrected height and contextual references on measured CE gradients."""
from . import R,sha,read,rows,dump,encode,engine,EOS
from .plan import verify,DATA,SPECS
from .referents import gradients
from .prior import FIRST,SECOND
import sys,math

def check(tag,stage):
    plan=verify()
    assert R==SECOND and stage in ('short','full')
    p=R/(stage+'_check01')/'verified.json'
    m=read(p)
    proof=R/('weights_'+stage+'01')/'verified.json'
    w=read(proof)
    assert w['proof']==sha(p) and m['mode']==stage and set(m['runs'])==set(SPECS)
    assert plan['smoke']==[72,38,77,79] and m['matched']==(4 if stage=='short' else 128)
    ledger=rows(DATA/'ledger.jsonl');before=rows(FIRST/'data02/ledger.jsonl')
    changed=[i for i,x in enumerate(ledger) if x['text']!=before[i]['text']]
    fixed=[i for i,x in enumerate(ledger) if x['first']!=before[i]['first']]
    assert [i+1 for i in changed]==read(DATA/'verified.json')['full_changed'] and fixed==[38,77,79]
    assert not set(changed)&set(fixed)
    table={};prefix={}
    for k,name in m['runs'].items():
        if k in ('raw','b0'):continue
        d=R/name
        v=read(d/'verified.json')
        assert m['artifacts'][k]==sha(d/'verified.json') and v['teacher_unchanged'] and v['reloaded']
        assert v['init']==w['fingerprint']['b0']!=w['fingerprint'][k]==v['final']
        fn=d/'result/rollouts.jsonl'
        assert sha(fn)==v['artifacts'][fn.name]
        samples={r['i']:r for r in rows(fn)}
        assert len(samples)==m['matched'] and samples.keys()>=set(plan['smoke'])
        table[k]=samples
        for i in fixed:
            x=samples[i]
            assert x['id']==ledger[i]['id'] and x['input_shift_verified']
            masked=len(x['gold'])-sum(x['keep'])
            use_first=SPECS[k][0]=='first'
            assert x['gold'][masked:]==(encode(ledger[i]['first']) if use_first else encode(ledger[i]['text'])+[EOS])
            if not use_first:continue
            if i==77:assert engine().decode(x['gold'][:masked])=='小同学，'
            assert x['ce_gradient'][:masked]==[0]*masked and x['keep'][:masked]==[0]*masked
            g=x['ce_gradient'][masked:]
            assert len(g)==sum(x['keep']) and all(math.isfinite(v) and v>=0 for v in g) and max(g)>0
            prefix.setdefault(str(i+1),{})[k]=dict(masked=masked,zeroed=masked,active=len(g),
                nonzero=sum(t>0 for t in g),minimum=min(g),maximum=max(g),weight=x['ce_weight'])
    old='另一组对边之间的垂直距离'
    new='这条底与它的对边之间的垂直距离'
    assert old in before[72]['text'] and new in ledger[72]['text']
    assert not any(old in x[key] for x in ledger for key in ('text','first','excerpt','variant'))
    trace=gradients(ledger[72]['text'],new,{k:vals[72] for k,vals in table.items()})
    assert len(trace['groups'])==6 and all(t['weight']==(.5 if SPECS[k][1] else 1.) for k,t in trace['groups'].items())
    other={}
    if stage=='full':
        # Test direct CE after decoding all edited demonstrations, without the stop token.
        for i in changed:
            actual=[]
            for k,data in table.items():
                x=data[i]
                if SPECS[k][0]=='first' and ledger[i]['first_tokens']:
                    # For 14, 22 and 24 the demonstration changed but only B1/B2/B5 use it.
                    assert x['gold']!=encode(ledger[i]['text'])+[EOS]
                    assert x['gold'][-sum(x['keep']):]==encode(ledger[i]['first'])
                    continue
                assert x['gold']==encode(ledger[i]['text'])+[EOS] and all(x['keep']) and max(x['ce_gradient'])>0
                actual.append(k)
            assert set(actual)==({'b1','b2','b5'} if ledger[i]['first_tokens'] else set(table))
            other[str(i+1)]=actual
    output=R/tag;output.mkdir()
    dump(output/'verified.json',dict(mode=stage,source=sha(__file__),cross=sha(p),weights=sha(proof),
         plan=sha(R/'plan.json'),revision=plan['revision'],height=trace,prefix=prefix,full=other,api=0))
    print('confirmed',stage,trace,prefix)
if __name__=='__main__':check(*sys.argv[1:])
