"""Checks of raw-text identity and strict criteria for the local reading page."""
import json
import pytest
from scripts.experiments.tutor_bridge20.examples import encode, cut_text, reader_vote


def test_quoted_markup_kept_as_data():
    x=dict(text="</script>\n + & ? 中文 ' \u2028<script>")
    assert "<" not in encode(x) and "&" not in encode(x) and json.loads(encode(x))==x
    with pytest.raises(ValueError):
        encode({"x":float("nan")})


def test_original_must_have_unique_anchored_error_after_cut():
    row=dict(old="a. b-c!",retained="a.",start=3,anchor=dict(phrase="b-c",offset=4))
    assert cut_text(row)==["a."," ","b-c","!"]
    for delta in [dict(start=2),dict(retained="a. b"),dict(old="a. b-c, b-c"),dict(anchor=dict(offset=6,phrase="b-c"))]:
        with pytest.raises(AssertionError):
            cut_text(dict(row,**delta))


def test_strict_pass_requires_five_conditions():
    sample=dict(tag="R1000",strict=True,reason="Given reason.")
    assert reader_vote(sample)["ok"]
    for tag in ["R0000","R1100","R1010","R1001","U1000","P1000","R10000",""]:
        with pytest.raises(AssertionError):
            reader_vote(dict(sample,tag=tag))
