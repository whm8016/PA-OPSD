"""Descriptive audit of the literal text already sent to the teacher, not of generated student responses."""
from .train_panel import *
from ..tutor_admit.assess import blind,labels,stats
from ..tutor_admit.explicit import status
def inputs(o):
    b=o.parent;root=b/'fit05_in';m=read(root/'manifest.json')
    assert (b/'fit05/launch.json').exists() and digest(root/'train.jsonl')==m['files']['train.jsonl']
    ts=data(b)['fit'];rs=records(b);assert rs==rows(root/'train.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    arms=dict(plain=rows(b/'fit01/result/fit.jsonl'),generic=[],skill=[])
    for t,r,x in zip(ts,rs,arms['plain'],strict=True):
        for k in ['generic','skill']:
            assert t['id']==r['id']==x['id']
            teacher=r['teacher'][k]
            assert teacher[2]['content']==x['content'] and teacher[:2]==t['public']
            y=teacher[-1]['content'].split('\n',1)[1]
            arms[k].append(dict(id=t['id'],tokens=tok.encode(y,add_special_tokens=False).ids,content=y,outside=False))
    o.mkdir();blind(o,ts,arms)
def summarize(o):
    b=o.parent;ts=data(b)['fit']
    assert ts==rows(b/'materials01/people.jsonl')
    by=labels(o,'materials01','dk_inputs01')
    out=stats(by)
    assert len(by)==72
    for k,z in out.items():
        del z['limit'],z['outside']
        for t in ts:
            v=by[t['i'],k];v['pass_checked']=bool(v['ok'] and status(t,v['text']))
            add(o/'details.jsonl',v)
        z['passed']=sum(by[t['i'],k]['pass_checked'] for t in ts)
        print(k,z)
    write(o/'summary.json',dict(arms=out,sha=digest(o/'details.jsonl')))
if __name__=='__main__':{'inputs':inputs,'summary':summarize}[sys.argv[2]](Path(sys.argv[1]))
