from scripts.experiments.tutor_reflect.report import *
from scripts.experiments.tutor_reflect.propose import teacher
import pytest
B=PRE.parent/'tutor_reflect_20261217_r1'
def test_holm():
    assert holm({'b':.021,'c':.9,'a':.02})==dict(a=.06,b=.06,c=.9)
    for trial in ['03','06']:
        v=read(B/('report'+trial)/'summary.json')
        assert holm({k:v['comparisons'][k]['valid_pass']['p'] for k in v['adjusted']})==v['adjusted']
def test_student_question_time():
    g=data(B)
    assert len(g['gate'])==16 and len(g['fit'])==24 and len(g['reserve'])==12
    for key in g:
        for other in g:
            if key==other:continue
            seen=exposed([e for t in g[key] for e in elements(t)])
            assert not any(hits(e,seen) for t in g[other] for e in elements(t))

def test_induction_quotes():
    import copy
    v=copy.deepcopy(skill(B))
    v['evidence'][0]['quote']='伪造原文不应通过'
    with pytest.raises(AssertionError):verify(v,next_jobs()[0])

def test_prompt():
    tok=Tokenizer.from_file(str(TOK));t=data(B)['gate'][0]
    y=teacher(t,'请先读一下本题。',tok)
    assert y['prompt']!=t['prompt'] and y['public'][1:]==t['public'][1:]
    assert t['public'][0]['content'] in y['public'][0]['content']
    assert '建议稿开始' not in tok.decode(t['prompt'])

def test_harm_veto():
    x=dict(n=16,valid_pass=3,linked=2,math=2,history=1,assume=4,direct=0,unclear=0)
    y=dict(x,valid_pass=7)
    assert screen(y,x,4,16)['candidate']
    for k,z in [('linked',1),('valid_pass',6),('math',3),('history',2),('assume',5),('direct',1),('unclear',2)]:
        assert not screen(dict(y,**{k:z}),x,4,16)['candidate']


def test_kl_reduction_and_teacher_freeze():
    import torch
    from scripts.experiments.tutor_reflect.objective import forward_kl
    torch.manual_seed(1216)
    z=torch.randn(10,17,requires_grad=True);t=torch.randn_like(z)
    y=forward_kl(z,t,2)
    assert torch.allclose(z.grad,(z.detach().softmax(-1)-t.softmax(-1))/20,atol=1e-7)
    assert y['tokens']==y['entries']==10 and y['error']<1e-7 and t.grad is None
    with pytest.raises(AssertionError):forward_kl(z,t.requires_grad_(),2)

def test_equal_external_review():
    from scripts.experiments.tutor_reflect.propose import make_jobs,SYS
    jobs=make_jobs(B,'gate')
    assert len(jobs)==32
    for i in {j['i'] for j in jobs}:
        g,s=sorted([x for x in jobs if x['i']==i],key=lambda t:t['arm'])
        assert g['messages'][1:]==s['messages'][1:]
        assert g['messages'][0]['content']==SYS and s['messages'][0]['content'].startswith(SYS)
        assert len(s['messages'][0]['content'])>len(SYS)

def test_revision_inputs_and_fallback():
    from scripts.experiments.tutor_reflect import locked
    js=locked.make(B,'gate')
    assert len(js)==32
    v=locked.inputs(B,'gate','advice02',['generic','skill'])
    for j,t in enumerate(data(B)['gate']):
        jobs=sorted([x for x in js if x['i']==t['i']],key=lambda x:x['arm'])
        assert jobs[0]['messages'][1]==jobs[1]['messages'][1]
        assert jobs[0]['messages'][0]['content']==locked.INSTRUCTION
        assert jobs[1]['messages'][0]['content'].startswith(locked.INSTRUCTION)
        for arm in v:
            z=v[arm][j]
            assert z['public'][:2]==t['public'] and z['prompt'][:len(t['prompt'])]==t['prompt']
            assert z['public'][2]['content']==rows(B/'fit01/result/gate.jsonl')[j]['content']
            if t['i']==367 and arm=='generic':
                assert z['public'][-1]['content'].split('\n',1)[1]==z['public'][2]['content']

def test_failed_arm_cannot_train(tmp_path):
    from scripts.experiments.tutor_reflect.train_panel import allowed
    dest=tmp_path/'report03'
    dest.mkdir()
    for f in ('full.jsonl','summary.json'):
        (dest/f).write_bytes((B/'report03'/f).read_bytes())
    (tmp_path/'原文核对.md').write_text('test',encoding='utf8')
    write(tmp_path/'admission.json',dict(stage='03',runs=['skill'],
        review=digest(tmp_path/'原文核对.md'),ratings=digest(dest/'full.jsonl')))
    with pytest.raises(AssertionError):allowed(tmp_path)

def test_actual_training_bundle():
    from scripts.experiments.tutor_reflect.train_panel import records
    train=records(B)
    assert train==rows(B/'fit05_in/train.jsonl')
    assert train[:2]==rows(B/'fit04_in/train.jsonl')
    assert data(B)['reserve']==rows(B/'fit05_in/check.jsonl')
    for t in train:
        g,s=[t['teacher'][tag] for tag in ['generic','skill']]
        assert g[:3]==s[:3] and g[:2]==t['public']
        for k in ('generic','skill'):
            assert t['private'][k][:len(t['prompt'])]==t['prompt']
            assert len(t['private'][k])>len(t['prompt'])
    failed=next(t for t in train if t['i']==30)['teacher']['skill']
    assert failed[2]['content']==failed[3]['content'].split('\n',1)[1]

def test_review_recounts(tmp_path):
    from scripts.experiments.tutor_reflect.review import verify_report
    for stage in ('03','06'):
        assert verify_report(B,stage,tmp_path)['students']==16
