from scripts.experiments.tutor_loss20.excerpts import position,compare,stats
import pytest

def test_excerpts_count_at_completion_not_reencoding():
    words=["小同学，","这里","3","×","4","=12","。",""]
    dec=lambda t:"".join(words[i] for i in t)
    tokens=list(range(len(words)))
    z=position(dec(tokens),"里3×4=",tokens,dec)
    assert z==dict(match="single",first=2,last=6,operators=["×","="])
    assert position(dec(tokens)," ",tokens,dec)["match"]=="blank"
    assert position(dec(tokens),"9",tokens,dec)["match"]=="missing"
    assert position("111","11",[0]*3,lambda t:"1"*len(t))["match"]=="repeated"

def test_intersections_keep_every_student():
    def make(n):
        return [dict(i=i,qid=str(i%3),text_only=i<86,main="P",disclosure="n",unfinished=i<n,
                      empty=False,at_limit=i<n,location=None) for i in range(140)]
    a,b=make(30),make(40)
    z=compare(a,b,[(4.,3.)]*140)
    assert sum(r["text"] for r in z.values())==86
    assert z["both_done"]["n"]==100 and z["both_done"]["official_descriptive"]["mean"]==1.
    assert z["no_longer_capped"]["n"]==10 and z["both_capped"]["n"]==30
    assert z["new_cap"]["n"]==0
    assert stats(a)["errors"]["n"]==0
    with pytest.raises(AssertionError):compare(a,b[:-1])

def test_partial_utf8_uses_first_visible_character():
    t=list("算错")
    dec=lambda ids:["","算","算\ufffd","算错"][len(ids)]
    got=position("算错","错",[2,3,4],dec)
    assert got["first"]==got["last"]==3
