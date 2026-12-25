import pytest
from scripts.experiments.correction22.fallback import contrast,PAIRS,stats,source
from scripts.experiments.correction22.privatecheck import source as clip
from scripts.experiments.correction22 import P,rows
from scripts.experiments.expert21 import encode

def test_positions():
    s="现在"+PAIRS[41][0]+"。"
    c=contrast(s,PAIRS[41])
    assert (c["new"],c["old"])==("0","5")
    assert c["k"]==len(encode("现在30除以人数，余数应该是"))
    for bad in (s+s,"少了引文"):
        with pytest.raises(AssertionError):contrast(bad,PAIRS[41])

def test_prefix_binding():
    x=rows(P/"fit.jsonl")[0]
    p=clip(x)
    assert p["flags"]["outside"]==0
    x["public"][-1]["content"]+="."
    with pytest.raises(AssertionError):clip(x)

def test_real_text_and_tags():
    xs,pairs=source()
    assert len(xs)==128 and len(pairs)==10
    assert len({x["id"] for x in xs})==128 and len({x["q"] for x in xs})==57
    assert sum(not x["image"] for x in pairs)==4
    for row in pairs:
        x=xs[row["i"]]
        assert row["a"]!=row["b"]==x["seq"][row["k"]]
        assert row["a"]==encode(x["text"].replace(row["before"],row["after"]))[row["k"]]

def test_compare_foreground():
    arms=["mix","ce","kl","teacher","base"]
    ls=[dict(i=i,q=str(i),nll={a:1 for a in arms},
       spot=dict(scores={a:dict(margin=(-1 if a=="kl" else 1)) for a in arms}) if i<10 else None,
       supervision={a:dict(fallback_ce=a=="ce",ce_here=a=="ce",ce_old=a=="ce",
                     kl_here=False,same_teacher=False) for a in arms[:3]}) for i in range(128)]
    x=stats(ls)
    assert x["kl"]["positive_to_negative"]==10 and x["kl"]["kl_here"]==[]
    assert x["ce"]["ce_old"]==list(range(10)) and x["ce"]["used"]["n"]==128
    assert x["base"]["mean_nll"]==1 and x["teacher"]["cuts"]["plus"]==10
