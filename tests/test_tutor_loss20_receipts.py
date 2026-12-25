import json
import pytest
from scripts.experiments.tutor_loss20 import receipts as m

def test_stages_cannot_mix_training_and_probes():
    assert m.kind('r1_fit01',dict(steps=32,api=0))=='128 人续训'
    assert m.kind('brief_smoke01',dict(steps=1,api=0,smoke=True))=='训练短批'
    assert m.kind('admit01',dict(steps=0,api=0,smoke=False))=='零更新前向'
    assert m.kind('word_smoke01',dict(steps=0,api=0))=='前向短批'
    for k,v in [('word_smoke01',dict(steps=32,api=0)),('r1_fit01',dict(steps=1,api=0)),
                ('brief_fit01',dict(steps=32,api=1)),('r1_fit01',dict(steps=32,api=0,smoke=True))]:
        with pytest.raises(AssertionError):
            m.kind(k,v)

def test_idle_needs_confirmation_and_empty_queue(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'R',tmp_path)
    stage='idle21592_01'
    p=tmp_path/stage
    p.mkdir()
    def save(key,**kw):
        (p/(key+'.json')).write_text(json.dumps(kw),'utf-8')
    save('verified',port=21592,uuid='EXAMPLE',idle=True,jobs=1,released=False,checked='2026-12-20')
    save('artifacts',port=21592,uuid='EXAMPLE',files=dict(group1=True))
    for name in ('first','second'):
        save(name,idle=True,gpu='EXAMPLE',queue=[])
    save('requested',port=21592)
    with pytest.raises(AssertionError):
        m.audit(stage,21592)
    save('visible',visible=True)
    assert m.audit(stage,21592)[1]['released'] is False
    with pytest.raises(AssertionError):
        m.audit(stage,21647)
    save('second',idle=True,gpu='EXAMPLE',queue=['new job'])
    with pytest.raises(AssertionError):
        m.audit(stage,21592)
