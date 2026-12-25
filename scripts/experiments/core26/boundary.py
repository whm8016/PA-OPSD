"""Local replay of the cards in the actual CORE26 payload, including the two filtered development rows."""
from . import *
from .plan import DATA,AUD,verify
from ..dk_joint42.state import state,summarize,raw
from ..study_cards.classifier_content import fields,unpack,kind
from collections import Counter
import sys

def one(x,pool,i):
    v=pool[x['id']]
    # The current runs filter previous same-item examples in both sets.
    a=state(x,v,i,True)
    c,h=unpack(v);cur=fields(c)
    exact=[fields(t) for t in h if fields(t)['date']<cur['date'] and fields(t)['qid']==cur['qid']]
    assert not a['visible_same'] and a['earlier_same']==len(exact)
    assert a['strict']+a['tied']==199
    vis=card(x)['可引用历史']
    assert all(fields(t)['qid']!=cur['qid'] and fields(t)['date']<cur['date'] for t in vis)
    # Only the identifier and the prediction, never the label, determine the public conditioning.
    assert x['public'][-1]['content'].count('预测诊断：'+str(x['prediction']))==1
    return dict(a,old_same_right=sum(r['result']=='正确' for r in exact),id=x['id'],image='image_' in c)

def check(tag):
    p=verify()
    d=R/tag;d.mkdir();z={}
    for key,fn in [('fit','sft_legacy.jsonl'),('dev','dev_prompts.jsonl')]:
        file=raw/fn
        assert sha(file)==read(raw/'manifest.json')['files'][fn]
        src={x['sample_id']:x for x in rows(file)}
        ls=rows(DATA/(key+'.jsonl'))
        assert [x['id'] for x in ls]==p[key]
        table=[one(x,src,i) for i,x in enumerate(ls,1)]
        lines(d/(key+'.jsonl'),table)
        shown=Counter(y for x in table for role in x['roles'] for y in role)
        z[key]=dict(summarize(table),visible=sum(x['visible'] for x in table),roles=dict(shown),
                    q=len({x['q'] for x in table}),actual=sha(DATA/(key+'.jsonl')),archive=sha(file))
    assert z['fit']['filtered']==[43] and z['dev']['filtered']==[46,136]
    assert not z['fit']['visible_same'] and not z['dev']['visible_same']
    strict=rows(AUD/'dev_overlap.jsonl')
    assert {x['q'] for x in rows(d/'fit.jsonl')}.isdisjoint({x['q'] for x in strict})
    assert {x.split('||')[0] for x in p['fit']}.isdisjoint({x.split('||')[0] for x in p['dev']})
    overlap={flag:sum(x[flag] for x in strict) for flag in strict[0] if isinstance(strict[0][flag],bool)}
    overlap['strict_text']=sum(x['strict'] and x['text'] for x in strict)
    assert overlap['strict']==72 and overlap['strict_text']==47
    dump(d/'verified.json',dict(api=0,code=sha(__file__),plan=sha(R/'plan.json'),actual=z,overlap=overlap,
       files={q.name:sha(q) for q in d.iterdir()}))
    print('public cards',[(k,z[k]['n'],z[k]['visible']) for k in z],'overlap',overlap)
if __name__=='__main__':check(sys.argv[1])
