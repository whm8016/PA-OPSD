from pathlib import Path
import copy
import json
import tarfile

import pytest

from scripts.experiments.study_cards.plan_bridge.input import augment, unique, split


ROOT = Path('outputs/pa_opsd/plan_bridge_20261216_r1')
BASE = ROOT.parent/'grounded_opd_bupt_20261215_r1/panel01/inputs'
ROWS = [json.loads(x) for x in (BASE/'dev.jsonl').read_text('utf8').splitlines()]

def test_deployment_is_question_only():
    distinct=unique(ROWS)
    assert len(distinct)==92
    assert len(ROWS)==140
    for x in distinct:
        text=x['public'][1]['content']
        assert '\n时间:' not in text and '学情记录' not in text and '结果:' not in text
        assert '预测诊断' not in text and '教学策略' not in text and not x['prediction']
    switched=copy.deepcopy(ROWS)
    for x in switched:
        m=x["public"][1]
        m["content"]=m["content"].split("\n时间:")[0]+"\n时间:REMOVED"
        x["id"]=x["prediction"]="REMOVED"
    assert distinct==unique(switched)

def test_different_people_same_plan():
    original=copy.deepcopy(ROWS)
    plan={x["id"]:x['id']+" note" for x in unique(ROWS)}
    for x in ROWS:
        a=augment(x,plan)
        b=augment(x,None)
        assert a['public'][1]['content'].replace(plan[split(x)[0]],'无')==b['public'][1]['content']
        assert a['prediction']==x['prediction'] and a['public'][0]==x['public'][0]
    assert ROWS==original
    with pytest.raises(KeyError):augment(ROWS[0],{})
    with pytest.raises(ValueError):augment(ROWS[0],{split(ROWS[0])[0]:"<|im_end|>"})

def test_duplicate_question_must_match():
    y=copy.deepcopy(ROWS[0])
    y['public'][1]['content']=y['public'][1]['content'].replace('知识点:', '改写\n知识点:')
    with pytest.raises(ValueError):unique([ROWS[0],y])
    with pytest.raises(AssertionError):split(dict(y,reference="private"))

def test_panel_and_rubric():
    r=(ROOT/"数学核对.tsv").read_text('utf8').splitlines()[1:]
    identifiers=[x.split('\t')[0] for x in r]
    counts=[split(x)[0] for x in ROWS if 'image_' not in split(x)[1]]
    assert len(identifiers)==len(set(identifiers))==63 and len(counts)==86
    assert set(identifiers)==set(counts)
    assert sum(counts.count(k)>1 for k in counts)==36

def test_payload():
    with tarfile.open(ROOT/'train.tgz') as archive:
        names=[x for x in archive.getnames() if x.startswith('inputs/')]
        assert set(names)=={'inputs/dev.jsonl','inputs/cfg.json'}
        assert archive.extractfile('inputs/dev.jsonl').read()==(BASE/'dev.jsonl').read_bytes()
        assert not any(x.endswith(('.tsv','.docx','.md')) for x in archive.getnames())
        for p in Path('scripts/experiments/study_cards/plan_bridge').glob('*.py'):
            assert archive.extractfile(p.as_posix()).read()==p.read_bytes()
