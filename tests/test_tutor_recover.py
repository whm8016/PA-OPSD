from scripts.experiments.tutor_recover.study import (
    source, ORDER, screen, jobs, panel24, elements, exposed, hits, facts, cards2, prompts2, rows, Path, json, re
)
B=Path('outputs/pa_opsd/tutor_recover_20261217_r1')
def test_identical_cases_and_shuffle():
    js=jobs()
    one,mixed,full=[json.loads(j['messages'][-1]['content'])['记录'] for j in js]
    assert len(full)==5
    for a,b,c in zip(one,mixed,full,strict=True):
        assert a['visible']==b['visible']==c['visible']
        assert a['drafts'][0]['text']==c['drafts'][-1]['text']
        assert sorted(x['text'] for x in c['drafts'])==sorted(x['text'] for x in b['drafts'])
        assert c['drafts']!=b['drafts']
def test_no_visible_overlap():
    subjects=panel24()
    assert len(set(facts(t)[0] for t in subjects))==24
    seen=exposed([e for x in source() for e in x['visible']]+[e for t in rows(ORDER/'fit05_in/train.jsonl') for e in elements(t)])
    assert not any(hits(e,seen) for t in subjects for e in elements(t))
def test_no_numeric_examples():
    cards=cards2(B);tails=prompts2(cards)
    assert len(set(tails.values()))==5
    for k,v in cards.items():
        assert not re.search(r'\d',tails[k])
        assert v['raw']['good'] not in tails[k] and v['raw']['bad'] not in tails[k]
def test_gates():
    t={k:dict(ok=5,target=2,n=24,unclear=0,assume=1,math=3,history=1,direct=0) for k in ('live3_plain','live3_principle','x')}
    assert not screen(t,'x')['passed']
    t['x']['target']=5
    assert screen(t,'x')['passed']
    for flag,value in [('unclear',2),('assume',2),('math',4),('history',2),('direct',1),('ok',4)]:
        old=t['x'][flag];t['x'][flag]=value
        assert not screen(t,'x')['passed']
        t['x'][flag]=old

def test_same_pupil_decomposition():
    from scripts.experiments.tutor_recover.recovery import transitions
    arms=dict(live1_plain={1,2},live2_plain={2,3},live3_plain={2,4},live3_chrono={1,3,4,5})
    items=[dict(i=i,name=k,target=i in s,use=i in s,ok=i!=3 or k!='live3_plain')
           for k,s in arms.items() for i in range(1,6)]
    v=transitions(items)
    assert v['groups']==dict(early_union=[1,2,3],lost=[1,3],strict_lost=[1],retained=[2],acquired=[4],never=[5])
    assert v['arms']['live3_chrono']==dict(target=[1,3,4,5],restored=[1,3],strict_restored=[1],novel=[5],regressed=[2],kept=[4])
    assert not v['arms']['live3_plain']['restored']
