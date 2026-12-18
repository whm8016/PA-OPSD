"""Materialize training-only token differences. No optimization or scoring."""
import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

from ..citation_alias.prepare import TOK

# Match both the contiguous original and the sentence-separated teacher example.
PATCH = {
    291: ("我看你平时的表现非常出色（正确率91%呢），只是这道关于‘多边形内角和’的新题可能还没转过弯来。", ""),
    327: ("刚才那道 $$7x = 24 + 3x$$ 你解得非常棒！现在的这道题其实是它的“升级版”，只是多了一个小括号。", "这道题的左边有一个小括号。"),
    413: ("我发现你最近的整体表现非常出色，正确率很高！不过，“平行四边形的面积”对你来说是一个全新的挑战。其实它", "平行四边形的面积"),
}
FORMAT = (("\times", r"\times"), ("\blacksquare", r"\blacksquare"))
ARMS = ("baseline", "gold", "teacher", "joint", "format")


def change(text, index, role, arm):
    assert role in ("gold", "teacher") and arm in ARMS
    if arm == "format":
        for old, new in FORMAT:
            text = text.replace(old, new)
        return text
    if index not in PATCH or arm not in (role, "joint"):
        return text
    old, new = PATCH[index]
    if role == "teacher":
        old = old.replace("！", "！\n").replace("。其实", "。\n其实")
    if text.count(old) != 1:
        raise ValueError(f"source mismatch at {index} {role}")
    return text.replace(old, new)


def run(src, out):
    assert __debug__
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest == "1fb95cfc837ec1aca8a1abe9d573c0d43f5167868767f9641e1cc958e6fd7f16"
    out.mkdir()
    tok = Tokenizer.from_file(str(TOK))
    rows = [json.loads(l) for l in src.read_text("utf8").splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 420
    patches = {a: [] for a in ARMS}
    for i, row in enumerate(rows, 1):
        if i in PATCH:
            assert '"可引用历史": []' in tok.decode(row["prompt"])
            assert all(row["keep"])
        for role in ("gold", "teacher"):
            ids = row[role]
            original = tok.decode(ids, skip_special_tokens=False)
            assert tok.encode(original, add_special_tokens=False).ids == ids
            for arm in ARMS:
                text = change(original, i, role, arm)
                if text == original:
                    continue
                result = tok.encode(text, add_special_tokens=False).ids
                assert tok.decode(result, skip_special_tokens=False) == text
                if role == "gold":
                    assert result[-1] == 151645 and result.count(151645) == 1
                    assert len(result) + len(row["prompt"]) <= 32768
                else:
                    assert text.endswith("<|im_end|>\n<|im_start|>assistant\n")
                    assert len(result) + 192 <= 32768
                if arm == "format":
                    assert not any(x in text for x in ("\t", "\b"))
                else:
                    assert not any(v in text for v in ("正确率91%", "7x = 24", "你最近的整体表现"))
                    assert [x for x in original if ord(x)<32 and x!="\n"] == [x for x in text if ord(x)<32 and x!="\n"]
                patches[arm].append(dict(i=i, id=row["id"], role=role,
                                         before=len(ids), after=len(result), tokens=result))
    summary = {}
    for arm, records in patches.items():
        changed = {role: [r["i"] for r in records if r["role"] == role]
                   for role in ("gold", "teacher")}
        for role, positions in changed.items():
            expected = [327, 348] if arm == "format" else list(PATCH) if arm in (role, "joint") else []
            assert positions == expected
        summary[arm] = changed
        (out / (arm + ".json")).write_text(json.dumps(records, ensure_ascii=False), "utf8")
    assert all(r in patches["joint"] for a in ("gold", "teacher") for r in patches[a])
    print(summary)
    (out / "manifest.json").write_text(json.dumps(dict(source=digest, changes=summary,
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), updates=0, n=len(rows)), indent=2), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
