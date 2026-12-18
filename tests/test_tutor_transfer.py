from pathlib import Path
from scripts.experiments.tutor_transfer.lessons import choose,truth,bounds
from scripts.experiments.tutor_transfer.exposure import TOK,PRE,elements,exposed,hits
from scripts.experiments.tutor_repair.task import rows
from tokenizers import Tokenizer
DATA=Path('outputs/pa_opsd/tutor_transfer_20261216_r1/panel01')
def test_role_exclusion():
    dev=rows(DATA/'dev.jsonl')
    train=rows(DATA/'train.jsonl')
    forbidden=exposed([elements(v)[0] for v in dev])
    assert all(not hits(x,forbidden) for t in train for x in elements(t))
    assert len({v['current'] for v in train})==17
    assert len({v['id'] for v in train})==68
    assert len([t for t in train if t['role']=='confirm'])==17
def test_exact():
    tok=Tokenizer.from_file(str(TOK));dev=rows(DATA/'dev.jsonl')
    v=rows(PRE/'fit01/result/live3_dev.jsonl')[22]
    first=truth(dev[22],v['content'])
    assert first and truth(dev[105],v['content']) is None
    a,b,ids=bounds(tok,v,first)
    assert a==0 and ids==v['tokens'][:b]
def test_no_random_padding():
    pool=[dict(current=i,reason='M') for i in [1,1,2,3,4]]
    assert not choose([],1,8)
    assert len(choose(pool,1,8))==5
    assert len({v['current'] for v in choose(pool,1,4)})==4


def test_question_paired_signs():
    from scripts.experiments.tutor_transfer.score import contrast
    def item(i,q,ok):return dict(i=i,q=q,joint=ok,math=ok,clean=ok)
    results={i:{'live':item(i,str(i//2),True),'frozen':item(i,str(i//2),False)} for i in range(4)}
    out=contrast(results,'live','frozen')
    assert out['questions']==2 and out['delta']==4 and out['p']==0.5
    assert contrast(results,'live','live')['p']==1

def test_no_train_confirmation():
    from scripts.experiments.tutor_transfer.blind import populations
    from scripts.experiments.tutor_repair.task import read
    d=list(populations(DATA.parent))
    assert sum('extra' in x[-1] for x in d)==49
    assert sum('transfer' in x[-1] for x in d)==62
    assert sum('unread' in x[-1] for x in d)==14
    held={x[2]['i'] for x in d if 'confirm' in x[-1]}
    for k in range(1,4):
        for x in read(DATA.parent/f'pool0{k}/pool.json'):
            assert {x['i'],x['donor']}.isdisjoint(held)
            assert x['i']!=x['donor']
