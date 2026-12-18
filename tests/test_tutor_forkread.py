from scripts.experiments.tutor_forkread.study import *
import torch,ast
def test_positions():
    s=ROOT.parent/'tutor_forkread_20261217_r1/fit02_in'
    ts=rows(s/'anchors.jsonl');zs=rows(ROOT/'fit01/result/plain.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    assert sum(t['at_risk'] for t in ts)==15
    assert sum(t['clean'] for t in ts)==16
    for t,v in zip(ts,zs,strict=True):
        assert v['id']==t['id']
        assert v['tokens'][:len(t['prefix'])+1]==t['prefix']+[t['observed']]
        assert (tok.decode([t['observed']]) in ('你','我们'))==t['at_risk']
        assert tok.decode(t['prefix'])==t['text']
    mm=read(s/'math.json')
    assert mm['actual'][:len(mm['prefix'])+3]==mm['prefix']+mm['wrong']
    assert tok.decode(mm['correct'])=='x/10' and tok.decode(mm['wrong'])=='10x'
def test_orientation_and_totals():
    from types import SimpleNamespace as NS
    f=Path('scripts/experiments/tutor_forkread/worker.py')
    fn,=[v for v in ast.parse(f.read_text('utf8')).body if isinstance(v,ast.FunctionDef) and v.name=='summary']
    env=dict(torch=torch,e=NS(tok=NS(decode=lambda x:str(x[0]))))
    exec(compile(ast.Module([fn],type_ignores=[]),str(f),'exec'),env)
    z=torch.tensor([.1,.3,.8,.2,.5,-.7])
    u=torch.tensor([.5,.3,.8,.2,.5,-2.7])
    ids={'你':1,'我们':2,'x':3,'1':0}
    v=env['summary'](z,ids,u,1)
    check_row(v,dict(subjects=ids))
    assert abs(compact(v)['mass']-float(z.softmax(0)[1:3].sum()))<1e-7
    assert v['observed']['rank']==3
    kl=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=z),torch.distributions.Categorical(logits=u))
    assert abs(float(kl)-v['to_plain'])<1e-6
def test_prefix_pairing():
    from scripts.experiments.tutor_transition.apply import skills
    assert len(skills(ROOT))==3
    m=read(ROOT.parent/'tutor_forkread_20261217_r1/fit02_in/manifest.json')
    assert all(m['files'][k+'.jsonl']==digest(ROOT/'fit01_in'/(k+'.jsonl')) for k in MODES)
