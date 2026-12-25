import pytest

from scripts.experiments.expert21 import encode
from scripts.experiments.expert21.token_audit import locate


def test_quote_inside_token_has_covering_interval():
    draft = dict(content="三角形", tokens=encode("三角形"))
    segment = dict(text=draft["content"], start=0, k=0)
    result = locate(draft, segment, "角")
    assert result["chars"] == [1, 2]
    assert result["tokens"] == [0, 1]
    assert result["covered"] == "三角" and not result["exact_edges"]


@pytest.mark.parametrize("quote", ["", "不存在", "哈哈"])
def test_missing_or_overlapping_quote_is_rejected(quote):
    draft = dict(content="哈哈哈", tokens=encode("哈哈哈"))
    with pytest.raises(ValueError, match="ambiguous"):
        locate(draft, dict(text="哈哈哈", start=0, k=0), quote)


def test_same_numeral_in_another_segment():
    text = "180。180。"
    draft = dict(content=text, tokens=encode(text))
    start = len(encode("180。"))
    result = locate(draft, dict(text="180。", start=4, k=start), "180")
    assert result["tokens"] == [start, start + 3] and result["exact_edges"]
