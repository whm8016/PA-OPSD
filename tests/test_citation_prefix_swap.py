import json
from scripts.experiments.study_cards.citation_prefix.paired_swap import swap
from scripts.experiments.study_cards.citation_prefix.rank_audit import status
from scripts.experiments.study_cards.citation_prefix.trace import fields


def fixture(rows):
    info = {"可引用历史":rows,"正确数":1}
    user="当前题\n[999]\n学情记录\n"+json.dumps(info,ensure_ascii=False)+"\n预测诊断：Recall Failure"
    return [dict(role="system",content="sys"),dict(role="user",content=user)]


def test_skip_shared_digit_and_other_prefix():
    table={str(i):i+15 for i in range(10)}
    ids={"121":1,"120":0,"137":0}
    slot={"pos":[17],"neg":[18],"prefix":"1"}
    rows=["[8]\n结果: 正确","[121]\n结果: 正确","[137]\n结果: 错误","[120]\n结果: 错误"]
    pub=fixture(rows)
    a=status(rows,ids,slot,table)
    assert a["first_digit"] and a["last_digit"] and not a["last_true"]
    new,positions=swap(pub,ids,slot,table)
    assert positions==(1,2) and pub==fixture(rows)
    changed=fields(new[1]["content"])[1]["可引用历史"]
    assert changed==[rows[0],rows[2],rows[1],rows[3]]
    assert not status(changed,ids,slot,table)["first_digit"]
    assert swap(new,ids,slot,table)[0]==pub


def test_two_positive_digits():
    ids={"10":1,"11":1,"12":0}
    slot={"pos":[15,16],"neg":[17],"prefix":"1"}
    table={str(i):i+15 for i in range(10)}
    rows=["[10]\n结果: 正确","[11]\n结果: 正确","[12]\n结果: 错误"]
    assert not status(rows,ids,slot,table)["first_equivalent"]
    assert swap(fixture(rows),ids,slot,table)[0]==fixture(rows[::-1])
