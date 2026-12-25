"""A separate comparison on the same v4 inputs. Does not launch or modify training or grading."""
from .common import *
from .target_review import V4
from .checks import LEGEND,RISKS
from .paired_metrics import features,paired,summary
from ..opd_evolution_research import content_deck as deck
import sys,re
def run(out,base,others,train):
    src=base/'students.jsonl';grade=V4/'score01'
    t=V4/'train01_formal/result/generate/responses.jsonl'
    audited=V4/'history01/annotated.jsonl';auditcfg=read(audited.parent/'config.json')
    assert auditcfg['review']==sha(V4/'review01/marks.txt') and auditcfg['source']==sha(V4/'release01/review.jsonl')
    assert read(train/'status.json')['paired_new_dev']==140
    assert all(sha(Path(f))==h for f,h in read(train/'config.json')['inputs'].items())
    assert sha(src)==read(base/'status.json')['students'] and sha(base/'report.json')==read(base/'status.json')['report']
    assert read(others/'summary.json')['valid']==140
    assert sha(grade/'results.jsonl')==read(grade/'verified.json')['sha']==read(others/'config.json')['inputs'][str(grade/'results.jsonl')]
    data=rows(src);rep=read(base/'report.json')
    assert sha(t)==read(V4/'train01_formal/checked.json')['outputs']
    dump(out/'config.json',dict(api=0,training=False,external_marking='Codex, version known',seed=42,repeats=20000,
        sources={str(f):sha(f) for f in [src,t,audited,grade/'results.jsonl',others/'audit.jsonl',train/'status.json',
         V4/'release01/verified.json',V4/'review01/marks.txt',Path(__file__),HERE/'paired_metrics.py']}))
    sc,refs=deck.source()
    comparison=[]
    for x,y,z,g,v,w,ref in zip(data,rows(t),rows(audited),rows(grade/'results.jsonl'),rows(others/'audit.jsonl'),
                                rows(ROOT/'freeze01/local.jsonl'),refs,strict=True):
        assert x['id']==y['id']==z['id']==g['id']==v['id']==w['id']==ref['_key']
        new=x['arms']['new']
        assert z['i']==x['i'] and z['current']==x['current']
        assert z['positions']==new['positions'] and z['history']==new['card'] and z['pred']==new['prediction']==y['prediction']
        assert y['prompt']==w['arms']['new']['prompt'] and new['public']==w['arms']['new']['public']
        assert y['content']==z['content'] and g['pred']==sc._norm_text(y['content'])
        assert g['gold']==sc._norm_text(x['gold'])==sc._norm_text(ref['content'])
        assert g['result']['scores']==z['scores']==v['audit']['scores']
        assert len(y['tokens'])==z['n'] and z['stopped']==(y['tokens'][-1] in [151643,151645])
        assert z['stopped'] or z['n']==192
        code=z['code'];tags=set(code)-set('NH0123456789')
        assert tags<=LEGEND.keys()
        pos=[int(h) for h in code if h.isdigit() and int(h)]
        history=[new['card'][j-1] for j in pos]
        assert z['selected']==[new['positions'][j-1] for j in pos]
        m=dict(i=x['i'],label='supplement'+str(x['i']),history=code.startswith('H'),positions=pos,evidence=history,
            flags=sorted(tags),risk=bool(tags&RISKS),note=z['note'],code=code,official_positions=z['selected'])
        assert m['risk']==(z['category']=='无依据')
        item=dict(**{k:new[k] for k in ('public','prompt_len','positions','card','tied','prediction')},
            content=y['content'],stopped=z['stopped'],tokens=z['n'],scores=z['scores'],reason=g['result']['reason'],
            key=g['key'],source=v['audit']['raw'],mark=m)
        scoped=item
        if 'R' in tags and len({t[-2:] for t in history})>1:
            assert x['i']==114 and code=='H34QR'
            # The claim that the dessert shop question was incorrect contradicts event 3.
            # The name was confused with event 4. Keep both links but only 3 for the directional metric.
            assert '甜品店' in new['card'][2] and new['card'][2].endswith('正确') and '你答错了' in y['content']
            scoped={**item,'mark':{**m,'evidence':[new['card'][2]]}}
        item['metrics']=features(scoped)
        if scoped is not item:
            item['metrics'].update(on_first=False,not_on_first=False,ambiguous_target=True)
        x['arms']['retrained']=item
        if item['content']==new['content']:
            comparison.append(dict(i=x['i'],old_code=new['mark']['code'],other_code=code,
                risk_same=new['mark']['risk']==m['risk'],history_same=new['mark']['history']==m['history'],
                score_same=new['scores']==item['scores']))
    save(out/'exact_matches.jsonl',comparison)
    rep['arms']['retrained']=summary([x['arms']['retrained']['metrics'] for x in data])
    rep['supplement']=paired(data,'new','retrained')
    rep['end_to_end']=paired(data,'old','retrained')
    rep['extra_note']='Separate prior run. 107 changed training diagnoses. Same test prompts. History review with known group.'
    save(out/'students.jsonl',data);dump(out/'report.json',rep)
    dump(out/'status.json',dict(n=len(data),total=len(data)*4,report=sha(out/'report.json'),students=sha(out/'students.jsonl')))
    print('verified',len(data),'same responses',len(comparison))
if __name__=='__main__':run(Path(sys.argv[1]),*(ROOT/k for k in sys.argv[2:]))
