"""Small post-review corrections. Do not replace the frozen downstream extractor."""

import re
from dataclasses import replace

from .structure import CLAUSES, UNITS, extract

DIGITS = {s: str(i) for i, s in enumerate("零一二三四五六七八九十")}
DIGITS["两"] = "2"
WORD_K = re.compile(
    r"(?<![百千万零一二两三四五六七八九十])([一二两三四五六七八九十])(?=倍(?!数))"
)
WORD_D = re.compile(
    r"(倍(?:还|再|又)?[多少]了?)([一二两三四五六七八九十])(?=[人只本枚斤个件米块岁张根册])"
)
MOVEMENT = re.compile(
    r"从[^,;.]{1,12}(?:取|拿|移|抽|转)(?:出|走)?\d+[^,;.]{0,4}(?:放到|放入|放进|移到|转入|给|调到)[^,;.]{1,10}"
)
NO_STOCK = re.compile(
    r"每只.{0,5}分得|各分得|分给.{1,9}(?:每只|每人)|载重.{0,36}运(?:了)?\d+次|每辆.{0,12}运"
)
END = re.compile(
    r"(?:有|是|为|共|今年|原来有|买了|摘了|售书|得到|还剩|今年.{1,5})(?:\(\))?(?:多少|几)?"
    rf"(?:万|千)?[{UNITS}岁斤册盒袋颗名分寸](?:[\u4e00-\u9fff]{{0,4}})?$"
)


def adjust(s):
    old = extract(s)
    extra = []
    # Re-run only the ratio matcher on the normalized wording. Keep literal evidence.
    text = WORD_K.sub(lambda m: DIGITS[m[1]], s)
    text = WORD_D.sub(lambda m: m[1] + DIGITS[m[2]], text)
    new = old
    if text != s:
        v = extract(text)
        if (v.ratio, v.k, v.offset) != (old.ratio, old.k, old.offset):
            new = replace(new, ratio=v.ratio, k=v.k, offset=v.offset)
            extra.extend(m[0] + "倍" for m in WORD_K.finditer(s))
            extra.extend(m[0] for m in WORD_D.finditer(s))
    movement = MOVEMENT.search(s)
    cut = re.search(r"剪(?:掉|去|下)\d+米", s)
    nonstock = NO_STOCK.search(s)
    if movement and re.search(r"甲.{1,14}乙|乙.{1,14}甲|两[堆箱班筐层桶组]", s):
        new = replace(new, flow="transfer")
        extra.append(movement[0])
    elif cut and "绳" in s:
        new = replace(new, flow="out")
        extra.append(cut[0])
    elif nonstock and new.flow != "none":
        new = replace(new, flow="none")
        extra.append(nonstock[0])
    parts = [v for v in CLAUSES.split(s.replace("[图]", "")) if v]
    if len(parts) >= 2:
        a, b = parts[-2:]
        many = re.search(
            r"(?:人数|个数|数量|长度|年龄)(?:各是|分别是|分别为|各为)多少", s
        )
        # A numbered subquestion can contain two adjacent answer blanks.
        pair = all(
            END.search(re.sub(r"^\(\d+\)", "", q))
            and not re.search(r"\d|比|倍|总共", re.sub(r"^\(\d+\)", "", q))
            for q in (a, b)
        )
        if pair or (many and "[图]" in s and old.ratio == "multiple"):
            new = replace(new, target="pair")
            extra.extend([a, b] if not many else [many[0]])
        elif old.target == "other" and END.search(b) and not re.search(r"\d|倍", b):
            new = replace(new, target="single")
            extra.append(b)
    return replace(new, evidence=tuple(dict.fromkeys(old.evidence + tuple(extra))))
