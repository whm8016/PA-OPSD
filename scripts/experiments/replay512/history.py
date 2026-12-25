"""Offline inventory of archived 140-person response files. No model or API."""

import sys, json
from collections import Counter
from . import R, O, sha, read, rows, lines, dump, EOS


def audit(dest):
    dest.mkdir()
    ids = {x["id"] for x in rows(read(R / "plan.json")["groups"]["M2"]["old"])}
    groups = {}
    baseline = O / "dk_joint42_128_20261220_r1/baseline.jsonl"
    skip = Counter()
    for f in [baseline, *sorted(O.rglob("responses.jsonl"))]:
        if f.stat().st_size > 10000000:
            skip["large"] += 1
            continue
        try:
            xs = rows(f)
            if len(xs) != 140 or {x["id"] for x in xs} != ids:
                skip["panel"] += 1
                continue
            ts = [x["tokens"] for x in xs]
            if not all(
                isinstance(t, list) and t and all(type(i) == int for i in t) for t in ts
            ):
                skip["incomplete"] += 1
                continue
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError):
            skip["format"] += 1
            continue
        h = sha(f)
        if h in groups:
            groups[h]["paths"].append(str(f))
            continue
        unseen = Counter(len(t) for t in ts if not EOS.intersection(t))
        groups[h] = dict(
            sha=h,
            paths=[str(f)],
            n=len(ts),
            max=max(map(len, ts)),
            at192=sum(len(t) == 192 for t in ts),
            no_stop192=unseen[192],
            no_stop_by_length=dict(unseen),
            eos=sum(bool(EOS.intersection(t)) for t in ts),
        )
    lines(dest / "files.jsonl", groups.values())
    dump(
        dest / "summary.json",
        dict(
            files=sum(len(x["paths"]) for x in groups.values()),
            unique=len(groups),
            any192=sum(x["no_stop192"] > 0 for x in groups.values()),
            skip=dict(skip),
        ),
    )
    with (dest / "历史首答核对.md").open("x", encoding="utf8") as w:
        print("# 固定开发集 140 人归档首答的结束标记\n", file=w)
        print(
            "搜索 outputs/pa_opsd 中不超过 10 MB 的 responses.jsonl 及联合 42 的 baseline.jsonl。只列同一批 140 人、有完整词元序列的文件。相同文件按 SHA-256 合并。一个实验可能含多个文件，不能将行数等同于独立实验数。按 Qwen 的两个停止词元核对。没有停止标记仅表示记录里未见结束，其他保存协议可能去掉标记。表中最长值为实测长度，不能据此推定配置上限。\n",
            file=w,
        )
        print(
            "|归档|最长|长度等于 192|恰为 192 且无停止标记|其他长度未见停止标记|\n|---|---:|---:|---:|---:|",
            file=w,
        )
        for x in groups.values():
            f = x["paths"][0].replace(chr(92), "/")
            print(
                f"|[{f[16:]}](D:/OPSD/{f})|{x['max']}|{x['at192']}|{x['no_stop192']}|{140 - x['eos'] - x['no_stop192']}|",
                file=w,
            )
    print(read(dest / "summary.json"))


if __name__ == "__main__":
    audit(R / sys.argv[1])
