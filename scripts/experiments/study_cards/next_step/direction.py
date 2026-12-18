"""Create reversible word problems locally. Keep all solution fields off-device."""

import json
import random
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

from ..citation_alias.prepare import TOK, prompt
from ..lesson_rank.pack import OLD, extract, load, read, sha, write

FILE = Path(__file__).with_name("pairs.tsv")


def render(t, a, b, side):
    v = re.sub(r"\{([^{}|]+)\|([^{}|]+)\}", lambda m: m[1 + side], t)
    return v.format(a="$$" + str(a) + "$$", b="$$" + str(b) + "$$")


def generate():
    rng = random.Random(42)
    numbers = list(range(8000, 9900))
    rng.shuffle(numbers)
    seen = set()
    for j, line in enumerate(FILE.read_text("utf8").splitlines()):
        name, t = line.split("\t")
        for i in range(8):
            while True:
                b = rng.randint(3, 9)
                if j == 3:
                    a = rng.randint(123, 169)
                elif j == 4:
                    a = rng.randint(15, 29)
                elif j < 8:
                    a = rng.randint(23, 96)
                else:
                    a = b * rng.randint(4, 17)
                if (a, b) not in seen and a != b * b and a >= 10:
                    break
            seen.add((a, b))
            q = numbers.pop()
            for side in (0, 1):
                text = render(t, a, b, side)
                assert sorted(map(int, re.findall(r"\d+", text))) == sorted([a, b])
                y = (
                    (a + b if not side else a - b)
                    if j < 8
                    else (a * b if not side else a // b)
                )
                assert (
                    (y - b if not side else y + b) == a
                    if j < 8
                    else (y == a * b if not side else y * b == a)
                )
                yield {
                    "j": j,
                    "i": i,
                    "q": q,
                    "name": name,
                    "side": side,
                    "text": text,
                    "a": a,
                    "b": b,
                    "result": y,
                }


def build(root, out):
    out.mkdir()
    tok = Tokenizer.from_file(str(TOK))

    def enc(t):
        return tok.encode(t, add_special_tokens=False).ids

    src = OLD / "panel01/train.jsonl"
    assert sha(src) == load(OLD / "bundle.json")["train"]
    train = read(src)
    assert len({v["public"][0]["content"] for v in train}) == 1
    system = train[0]["public"][0]
    groups = list(generate())
    assert len(groups) == 256 and len({v["text"] for v in groups}) == 256
    assert not {str(v["q"]) for v in groups} & {extract(v["public"])[0] for v in train}
    groups.sort(key=lambda x: (x["i"], x["j"] % 8, x["j"] // 8, x["side"]))
    hidden = []
    public = []
    for idx, g in enumerate(groups):
        blank = {
            "相关作答数": 0,
            "正确数": 0,
            "距最近相关作答天数": None,
            "同题型相关历史": [0, 0],
            "可引用历史": [],
        }
        msg = (
            f"当前题\n[{g['q']}]\n填空: {g['text']}\n知识点: 应用题\n时间: 2021-06-01T08:00:00\n结果: 错误\n学情记录\n"
            + json.dumps(blank, ensure_ascii=False)
            + "\n预测诊断：Procedural Error\n教学策略：Stepwise Scaffolding\n请直接写教学反馈。"
        )
        chat = [system, {"role": "user", "content": msg}]
        head = prompt(tok, chat)
        requested = []
        for intro, options in [
            ("咱们先列出算式：", "+-" if g["j"] < 8 else "×÷"),
            ("先用", "加减" if g["j"] < 8 else "乘除"),
        ]:
            context = intro + str(g["a"])
            assert all(
                len(enc(c)) == 1 and enc(context + c) == enc(context) + enc(c)
                for c in options
            )
            assert tok.decode(head + enc(context), skip_special_tokens=False).endswith(
                "assistant\n" + context
            )
            requested.append(
                {"prefix": enc(context), "ids": [enc(c)[0] for c in options]}
            )
        assert head == prompt(tok, chat) and len(head) < 512
        hidden.append({**g, "context": chat, "index": idx})
        public.append({"index": idx, "head": head, "requests": requested})
    write(out / "key.jsonl", hidden)
    write(out / "inputs.jsonl", public)
    meta = {
        "seed": 42,
        "families": 16,
        "pairs": 128,
        "raw": 32,
        "checks": {
            str(p): sha(p)
            for p in [
                src,
                TOK,
                root / "方向预案.md",
                out / "inputs.jsonl",
                out / "key.jsonl",
                Path(__file__),
                FILE,
            ]
        },
    }
    (out / "binding.json").write_text(json.dumps(meta, indent=2), "utf8")
    print(len(public), max(len(x["head"]) for x in public))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:3]))
