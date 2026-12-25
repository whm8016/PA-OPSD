"""Release only after the complete transfer, masked review and local official reparse agree."""
from .common import *
from .checks import marks,blind_data
from .paired_metrics import features,paired,summary
from ..opd_evolution_research import content_deck as deck
from collections import Counter
import sys
def audit(root,replay,screen):
    stream=root/'stream01'
    full=root/'full01_21647/result/responses.jsonl'
    cfg=read(root/'freeze01/config.json')
    rec=read(root/'watch_full01_21647/verified.json')
    assert rec['hash']==sha(full) and rec['n']==280
    r=rec['receipt'];assert r['grad']==r['trainable']==r['updates']==0 and r['before']==r['after'] and r['adapter']==PIN
    assert cfg['public']==sha(PUBLIC) and cfg['adapter']==PIN
    assert cfg['sources']=={k:sha(v) for k,v in SRC.items()}
    assert all(read(stream/f'ready{x:02}.json')['sha']==sha(stream/f'block{x:02}.jsonl') for x in range(14))
    assert b''.join((stream/f'block{x:02}.jsonl').read_bytes() for x in range(14))==full.read_bytes()
    prior=CTRL/'generate/responses.jsonl'
    assert sha(prior)==read(BASELINE/'source.json')['responses']
    frozen=root/'freeze01/local.jsonl'
    assert sha(frozen)==read(root/'freeze01/status.json')['hashes']['local.jsonl']
    req=root/'rebuild01/requests.jsonl'
    assert sha(req)==read(req.parent/'status.json')['sha']
    proof=read(screen/'config.json')
    review=root/'review01/marks.txt'
    assert proof['mark']==sha(review)
    b=blind_data();labels=marks(review,b)
    assert len(b)==140 and len(labels)==proof['n']==len(rows(screen/'checked.jsonl'))
    keys=[z for f in sorted(stream.glob('key*.jsonl')) for z in rows(f)]
    assert len(keys)==len(labels) and set(labels)=={z['label'] for z in keys}
    names={(z['i'],arm):z['label'] for z in keys for arm in z['arms']}
    assert len(names)==420
    scores=rows(root/'content01/all.jsonl')
    assert len(scores)==280 and len(set((z['arm'],z['id']) for z in scores))==280
    assert scores==[z for i in range(14) for z in rows(root/f'content01/scores{i:02}.jsonl')]
    g={(z['id'],z['arm']):z for z in scores}
    g.update({(z['id'],'retain'):z for z in rows(BASELINE/'results.jsonl')})
    assert len(g)==420
    evidence={(z['id'],z['arm']):z['audit'] for z in rows(replay/'audit.jsonl')}
    assert len(evidence)==420 and set(evidence)==set(g)
    source={(z['id'],z['arm']):z for z in rows(full)}
    source.update({(z['id'],'retain'):z for z in rows(prior)})
    assert len(source)==420
    sc,refs=deck.source()
    records_out=[]
    for j,(q,p,x,ref) in enumerate(zip(rows(req),rows(frozen),b,refs,strict=True),1):
        student=q['id']
        assert student==p['id']==ref['_key'] and j==x['i']==q['i']
        out={**q,'arms':{},'gold':ref['content']};del out['versions']
        assert q['current']==x['current'].removeprefix('当前题\n').rstrip()
        for k in SRC:
            target=(student,k)
            a=q['versions'][k];v=p['arms'][k];d=source[target];judge=g[target]
            assert judge['pred']==sc._norm_text(d['content']) and judge['gold']==sc._norm_text(ref['content'])
            assert evidence[target] is not None and judge['result']['scores']==evidence[target]['scores']
            assert d['prompt']==v['prompt'] and d['prediction']==v['prediction']==a['prediction']
            assert a['card']==records(v)
            label=names[(j,k)];mark=labels[label]
            reply=next(h for h in x['replies'] if h['label']==label)
            assert mark['i']==j and mark['quoted']==reply['content']==d['content']
            assert sorted(x['stems'][pos-1] for pos in reply['positions'])==sorted(a['card'])
            assert all(t in a['card'] for t in mark['evidence'])
            mark={**mark,'official_positions':[pos for pos,old in zip(a['positions'],a['card'],strict=True) if old in mark['evidence']]}
            mark.pop('quoted')
            model=dict(**a,content=d['content'],tokens=len(d['tokens']),stopped=d['tokens'][-1] in r['stops'],
                 mark=mark,scores=judge['result']['scores'],reason=judge['result']['reason'],
                 key=judge['key'],source=evidence[target]['raw'],public=v['public'])
            model['metrics']=features(model)
            out['arms'][k]=model
        assert out['arms']['old']['prediction']==out['arms']['new']['prediction']
        records_out.append(out)
    return records_out

def analyze(t):
    assert len(t)==len(set(z['id'] for z in t))==140 and len({z['qid'] for z in t})==92
    rep={'arms':{k:summary([v['arms'][k]['metrics'] for v in t]) for k in SRC},'paired':paired(t)}
    rep['by_group']={name:paired([z for z in t if z['group']==name],repeats=0) for name in ('identical','reordered','changed')}
    rep['by_first']={name:paired([z for z in t if z['first_changed']==flag],repeats=0) for name,flag in [('changed',True),('same',False)]}
    rep['reference']={k:paired(t,a='retain',b=k) for k in ('old','new')}
    rep['sensitivity']={}
    for k in SRC:
        data=[z['arms'][k] for z in t]
        rp={}
        for key,pred in [('has_wrong',lambda x:x['metrics']['has_negative']),
                         ('only_right',lambda x:not x['metrics']['has_negative'] and x['card']),
                         ('only_wrong',lambda x:x['metrics']['only_negative']),
                         ('no_card',lambda x:not x['card']),('risk',lambda x:x['mark']['risk']),
                         ('uncertain',lambda x:'U' in x['mark']['flags']),
                         ('supported',lambda x:x['metrics']['certain']),('negative_target',lambda x:x['metrics']['negative_target'])]:
            records=[z['metrics'] for z in data if pred(z)]
            rp[key]=summary(records) if records else None
        rep['sensitivity'][k]=rp
    rep['same_text']=sum(x['arms']['old']['content']==x['arms']['new']['content'] for x in t)
    rep['risk_transitions']=[dict(i=x['i'],qid=x['qid'],group=x['group'],first_changed=x['first_changed'],
               versions={k:{m:x['arms'][k]['metrics'][m] for m in ('content','history','risk','R','negative_target')} for k in ['old','new']})
               for x in t if any(x['arms'][k]['metrics']['risk'] for k in ['old','new'])]
    return rep

def run(out,replay,screen):
    sources=[ROOT/v for v in ['PLAN.md','review01/protocol.md','review01/marks.txt','review01/evidence_notes.jsonl',
        'freeze01/status.json','admit01/status.json','rebuild01/requests.jsonl','content01/status.json','content01/all.jsonl',
        'watch_full01_21647/verified.json','full01_21647/result/responses.jsonl']]+[replay/'audit.jsonl',screen/'checked.jsonl',
        HERE/'paired_report.py',HERE/'paired_metrics.py',HERE/'checks.py',BASELINE/'results.jsonl']
    dump(out/'config.json',dict(repeats=20000,seed=42,unit='student',resample='current problem',new_minus_old=True,api=0,
        inputs={str(p):sha(p) for p in sources}))
    t=audit(ROOT,replay,screen)
    save(out/'students.jsonl',t)
    stats=analyze(t)
    dump(out/'report.json',stats)
    dump(out/'status.json',dict(n=len(t),total=len(t)*3,report=sha(out/'report.json'),students=sha(out/'students.jsonl')))
    print('Paired and checked',len(t),stats['paired']['clusters'])
if __name__=='__main__':run(Path(sys.argv[1]),ROOT/sys.argv[2],ROOT/sys.argv[3])
