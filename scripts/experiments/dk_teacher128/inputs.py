import re
import sys

from . import ARMS, R, lines, load, read, rows


def get(kind, i):
    for d in (kind, kind + "_retry"):
        p = R / d / f"{i:03}.json"
        if p.exists():
            obj = read(p)
            assert obj["model"] == "deepseek-v4-flash"
            c = obj["choices"][0]
            return (c["message"]["content"] or "").strip(), c["finish_reason"]
    return "", "missing"


def norm(s):
    return re.sub(r'[\s，。！？；：、,.:;“”「」‘’"\'\\$（）()【】\[\]]', "", s)


def validate(text, draft):
    parts = re.split("[｜|]", text, maxsplit=2)
    if len(parts) != 3 or parts[0].strip() != "修改":
        return False
    quote = norm(
        re.sub(r'^原稿(?:中的|中|的)?[：:]?\s*(?=[“「"‘])', "", parts[1].strip())
    )
    return bool(len(quote) >= 2 and quote in norm(draft) and parts[2].strip())


def build_arm(arm):
    assert arm in ARMS
    f, d = load()
    if arm == "feedback":
        draft = rows(R / "draft.jsonl")
    output = []
    info = []
    for i, x in enumerate(f):
        ex = {k: x[k] for k in ("id", "public", "prediction", "content")}
        if arm in ("joint", "feedback"):
            ex["teacher"] = x["teacher"]
        if arm in ("demo", "feedback"):
            s, reason = get("demo" if arm == "demo" else "review", i)
            valid = (
                reason == "stop"
                and bool(s)
                and "<|im_" not in s
                and "<|endoftext|>" not in s
            )
            if arm == "demo":
                if valid:
                    ex["content"] = s
            else:
                assert x["id"] == draft[i]["id"]
                valid = valid and validate(s, draft[i]["content"])
                if valid:
                    ex["teacher"][1]["content"] += (
                        "\n同题旧稿的审稿意见（仅检视同类问题，事实以题面和可引用历史为准，勿提审稿或照抄旧稿）\n"
                        + s
                    )
            info.append(
                dict(i=i, id=x["id"], reason=reason, used=valid, chars=len(s), text=s)
            )
        output.append(ex)
    p = R / (arm + ".jsonl")
    if not p.exists():
        lines(p, output)
    assert rows(p) == output
    if info:
        a = R / (arm + "_source.jsonl")
        if not a.exists():
            lines(a, info)
        assert rows(a) == info
        print(arm, sum(r["used"] for r in info), "used", flush=True)
    return output


if __name__ == "__main__":
    for arm in sys.argv[1:]:
        build_arm(arm)
