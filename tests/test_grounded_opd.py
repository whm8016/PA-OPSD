from pathlib import Path
import json
import torch
from scripts.experiments.study_cards.grounded_opd import panel,run

ROOT=Path('outputs/pa_opsd/matched420_bupt_20261215_r1/panel01/inputs')


def test_on_actual_training_pairs():
    def load(n):
        return [json.loads(l) for l in (ROOT/n).read_text('utf8').splitlines()]
    rr=[panel.make(a,b) for a,b in zip(load('sft420.jsonl'),load('neutral420.jsonl'),strict=True)]
    assert len(rr)==420 and sum(bool(x['spans']) for x in rr)==202
    assert sum(not x["good"] for x in rr)==22
    assert '2427' in rr[0]["content"] and '[2427]' not in rr[0]['teacher'][1]['content']
    for r in rr:
        demo=r['teacher'][1]['content'].split('（仅供备课）\n')[1].split('\n请按给定学情')[0]
        qid=r['public'][1]['content'].splitlines()[1][1:-1]
        assert set(panel.BRACKET.findall(demo))<={qid,*r["good"]}
        assert all("仅供备课" not in x["content"] for x in r["public"])


def test_equal_mass_and_local_gradient():
    z=torch.arange(24.).reshape(4,6).requires_grad_()
    target=torch.tensor([0,1,2,3])
    keep=torch.tensor([0,0,1,1])
    u,w=run.losses(z,target,keep,'uniform')
    a,b=run.losses(z,target,keep,'route')
    assert w==0.5 and b==0.75
    ug=torch.autograd.grad(u,z)[0]
    ag=torch.autograd.grad(a,z)[0]
    assert not ag[:2].count_nonzero() and ug[:2].count_nonzero()
    torch.testing.assert_close(ag[2:],ug[2:])
    c,d=run.losses(z,target,torch.ones_like(keep),'route')
    assert torch.equal(c,u) and d==w
    assert panel.target_mask([(0,1),(1,3),(3,5)],[(2,3)])==[1,0,1,1]
