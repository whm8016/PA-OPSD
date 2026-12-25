import pytest
from scripts.experiments.correction22.reanchor import trim,recut
from scripts.experiments.correction22.edit import draft,encode,decode

@pytest.mark.parametrize("s,t",[("，2. 请再算算。","请再算算。"),("3.14是圆周率的近似值。","3.14是圆周率的近似值。"),("， ，先算","，先算"),("）然后呢？","）然后呢？")])
def test_minimal_strip(s,t):
    assert trim(s)==t

def test_early_causal_fork():
    old=draft(encode("小同学，你已经完全掌握这一步了。现在请口算。"))
    a=recut(old,"，1. 请写出带余除法式子。",12)
    assert a["status"]=="read" and a["proposed"]=="小同学，请写出带余除法式子。"
    k=a["k"]
    assert a["goal"][:k]==old["tokens"][:k] and a["goal"][k]!=old["tokens"][k]
    assert decode(a["goal"][:k])==a["before"]=="小同学，"
    assert decode(a["goal"])==a["proposed"]
    assert a["conditional_tokens"]==len(a["goal"])-k and a["earlier"]==12-k

def test_refusal():
    d=draft(encode("小同学，之前的知识点你已经掌握了。"))
    assert recut(d,"请写算式。",2)["status"]=="not_earlier"
    assert recut(d,"之前的知识点。",10)["status"]=="no_change"
    assert recut(d,"想想121题。",10,["121"],"鸡兔同笼。")["status"]=="possible_id"
    assert recut(d,"请将121分解。",10,["121"],"121只鸡。")["status"]=="read"
    assert recut(draft(encode("你都会了。")),"请继续。",40)["status"]=="no_address"
