from pathlib import Path
from collections import Counter
import pytest
import torch
from scripts.experiments.tutor_branch.reach import visits
from scripts.experiments.tutor_branch.loss import masked
from scripts.experiments.tutor_branch.paths import rows,read,digest,common,PRE

B=PRE.parent/'tutor_branch_20261216_r1'
data=pytest.mark.skipif(not (B/'reach01/trace.jsonl').exists(),reason='archived 7B run absent')

def test_visits():
    assert visits([3,4],[5,6],[3,2,5,6])==0
    assert visits([3,4],[5,6],[3,4])==0
    assert visits([3,4],[5,6],[3,4,7])==1
    assert visits([3,4],[5,6],[3,4,5,1])==2
    assert visits([3,4],[5,6],[3,4,5,6,7])==2

@data
def test_positions():
    xs=read(B/'probe01_in/lessons.json')
    assert len(xs)==6 and len(set(v['i'] for v in sum(xs[:2],[])))==8
    obs=rows(B/'reach01/trace.jsonl')
    assert sum(r['n'] for r in obs)==676 and [v['after'] for v in obs]==[1]*24
    people=rows(B/'source01/people.jsonl')
    assert len(set(t['id'] for t in people))==34
    assert not any(t['role']=='confirm' for t in people)
    assert set(Counter(t['current'] for t in people).values())=={2}
    items={v['key']:v for v in rows(B/'paths01/labeled.jsonl')}
    pairs=rows(B/'paths01/pairs.jsonl')
    assert len({x['i'] for x in pairs})==20
    for x in pairs:
        a,c=items[x['p']],items[x['n']]
        assert x['i']==a['i']==c['i'] and x['j']==common(a['tokens'],c['tokens'])
        assert a['tokens'][:x['j']]==x['prefix'] and a['first']==c['first']
    samples=rows(B/'spans03/examples.jsonl')
    assert len(samples)==13 and Counter(x['kind'] for x in samples)=={'H':9,'M':4}
    for x in samples:
        assert x['step']==items[x['teacher_span']]['tokens'][x['l']:x['r']]
        assert x['prefix']==items[x['case']]['tokens'][:x['k']]
        assert x['skip']==common(x['step'],x['reject'])
    for f,h in read(B/'probe01_in/manifest.json')['files'].items():assert digest(B/'probe01_in'/f)==h

@data
def test_omitted():
    xs=rows(PRE/'phase01/result/steps.jsonl')[0]
    y=torch.tensor(xs['labels'])
    d=y!=-100
    y[d]=torch.unique(y[d],return_inverse=True)[1]
    z=torch.randn(*y.shape,int(y.max())+2,generator=torch.Generator().manual_seed(1216),requires_grad=True)
    full=torch.ones(4)
    active=full.clone()
    active[xs['people'].index(149)]=0
    l,_=masked(z,y,full)
    part,per=masked(z,y,active)
    g1=torch.autograd.grad(l,z)[0]
    g2=torch.autograd.grad(part,z)[0]
    assert torch.allclose(part,per[active.bool()].sum()/4)
    assert torch.equal(g1[active.bool()],g2[active.bool()])
    assert torch.equal(g2.norm(dim=-1)>0,d&active.bool()[:,None])
    expected=z.softmax(-1).detach()
    a,b=torch.where(d)
    expected[a,b,y[a,b]]-=1
    expected*=d[:,:,None]*active[:,None,None]/(4*d.sum(1)[:,None,None])
    torch.testing.assert_close(g2,expected,atol=1e-7,rtol=1e-6)

@pytest.mark.skipif(not (B/'verify02/summary.json').exists(),reason='completed GPU return absent')
def test_table_and_provenance():
    from scripts.experiments.tutor_branch.paths import status
    import re
    records=rows(B/'impact02/labeled.jsonl')
    marks=read(B/'math02/总量复核.json')
    summary=read(B/'impact02/counts.json')['summary']
    table=[line.split('|')[1:-1] for line in (B/'结果.md').read_text('utf8').splitlines() if line.startswith('|')][2:]
    assert len(table)==len(marks)==12
    for row,(tag,score) in zip(table,marks.items(),strict=True):
        label,x,y,a,c,d=[v.strip().strip('*') for v in row]
        assert [x,y]==[score[str(i)][0].replace('未明','只提问') for i in (110,149)]
        if tag.startswith('omit'):assert label.endswith(tag[4:])
        if tag.startswith('short'):continue
        group=[r for r in records if r['name']==tag]
        counter=Counter(status(v) for v in group)
        assert counter==summary[tag]['status']==dict(bad=int(a),ok=int(c),unclear=int(d))
        assert len({v['i'] for v in group})==34
    a={v['name']:v['text'] for v in records if v['i']==110}
    assert a['full']==a['omit149'] and '一共的28块' in a['full']
    assert {k for k in a if k.startswith('omit') and '因为总数没变' in a[k]}=={'omit346','omit95'}
    h=read(B/'verify02/hashes.json')
    for path,value in h.items():assert digest(B/path)==value
    for name in ['结果.md','审阅.md','原稿追踪.md','论文边界.md']:
        for path in re.findall(r'\]\(([^)]+)\)',(B/name).read_text('utf8')):
            if not path.startswith('https://'):assert (B/path).exists(),path
    assert len(rows(B/'verify02/models.jsonl'))==11
    assert sum(r['count'] for r in rows(B/'verify02/models.jsonl'))==20
