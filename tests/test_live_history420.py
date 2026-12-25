"""Synthetic public student cases only. No saved data needed."""
from scripts.experiments.history_retrieval420.live import prepare,choose,render,NAMES,strict
import json

def text(q,day,result="正确",tag="倍数问题"):
    return f"[{q}]\n填空: 某数比另一数的2倍少3\n知识点: 应用题, {tag}\n时间: 2026-01-{day:02d}T12:00:00\n结果: {result}"

def test_guard_and_origin():
    row=dict(uid=901,question_info=text(1,10),history_info=[text(2,9),text(3,10),text(4,11),text(5,7,'未知'),text(6,5)])
    clean=prepare(row,{})
    assert clean['indices']==[5,1] and clean['card']['相关作答数']==2
    assert clean['x'].shape==(2,len(NAMES))
    for k in ['one','mix','dynamic','retain','rule']:
        js=choose(clean,{'rank':[0.]*len(NAMES)})[0][k]
        rec=render(clean,js,'Procedural Error')
        assert all(clean['h'][j]==row['history_info'][clean['indices'][j]-1] for j in js)
        assert 'Stepwise Scaffolding' in rec['public'][1]['content']
        assert '[3]' not in str(rec) and '[4]' not in str(rec)

def test_empty_history():
    r=prepare(dict(uid=902,question_info=text(1,10),history_info=[]),{})
    options,trace=choose(r,{'rank':[0.]*len(NAMES)})
    assert not any(options.values()) and not trace

def test_public_prefix():
    msg='### INTERACTION HISTORY\n'+text(3,4)+'\n\n### CURRENT QUESTION\n'+text(1,9)+'\n\n### MEMORY QUERIES\n- Q1: 题目'
    official=dict(sample_id='unseen',messages=[dict(role='system',content=''),dict(role='user',content=msg),dict(role='assistant',content='fake')],teacher_privileged='fake')
    assert strict(official)==(text(1,9),[text(3,4)],[1])
