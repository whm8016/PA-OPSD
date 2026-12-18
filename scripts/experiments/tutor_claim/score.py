from .build import *
from ..tutor_separate.score import grade,exact
from collections import Counter
def tab(xs,arms):
    outcome={};by={(x['i'],x['arm']):x for x in xs}
    ids=sorted(set(x['i'] for x in xs))
    for arm in arms:
        a=[by[i,arm] for i in ids]
        gain=[x['i'] for x in a if by[x['i'],'live']['ok'] and not x['ok']]
        loss=[x['i'] for x in a if not by[x['i'],'live']['ok'] and x['ok']]
        outcome[arm]=dict(n=len(a),**{k:sum(x[k] for x in a) for k in [*grade('O'),'template','empty','limit']},gain=gain,loss=loss,exact=exact(len(gain),len(loss)),
            same=sum(x['text']==by[x['i'],'live']['text'] for x in a),loose=sum(x['ok'] or x['code']=='A' for x in a))
    return outcome
def run(o,stage):
    b=o.parent;o.mkdir();d=b/'blind01'
    rec=read(d/'receipt.json')
    for k,h in rec['hashes'].items():assert digest(d/k)==h
    assert rec['raw']==digest(b/('audit_'+stage)/'raw.jsonl')
    marks=read(b/'claim_marks.json')
    blind={str(x['j']):x for x in rows(d/'blind.jsonl')}
    assert set(marks)==set(blind)
    data=[]
    for x in rows(d/'links.jsonl'):
        j=str(x['j']);z=blind[j];code,reason=marks[j]
        assert all(z[k]==x[k] for k in ('key','typ','i')) and reason
        item=dict(x,text=z['text'],code=code,reason=reason,**grade(code))
        add(o/'items.jsonl',item);data.append(item)
    assert len(data)==len({(v['typ'],v['i'],v['arm']) for v in data})==152
    arms=['live','static','pool','ce']
    dev=tab([x for x in data if x['typ']=='dev'],['base']+arms)
    train=tab([x for x in data if x['typ']=='train'],arms)
    assert all(x['n']==24 for x in dev.values()) and all(x['n']==8 for x in train.values())
    gen=rows(b/stage/'result/feedback.jsonl');live=[t for t in gen if t['tag']=='live']
    weighted=any(t['weights']!=live[0]['weights'] for t in live[1:])
    ok=weighted and all(dev['live']['ok']>dev[k]['ok'] for k in ['base','static','pool','ce']) and all(dev['live']['use']>=dev[k]['use'] and dev['live']['math']<=dev[k]['math'] for k in ['base','static'])
    for part in [dev,train]:print([(k,v['ok'],v['use'],v['history'],v['assume'],v['math']) for k,v in part.items()])
    print('changed',weighted,'gate',ok)
    write(o/'results.json',dict(dev=dev,train=train,weighted=weighted,gate=ok,hashes=[digest(b/'claim_marks.json'),digest(o/'items.jsonl')]))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
