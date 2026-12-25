"""Post hoc error flag. Does not score or classify unnumbered history."""

import re

from . import ARMS, R, lines, rows


def main():
    a = rows(R / "history_dev.jsonl")
    all_flags = []
    for k in ARMS:
        rr = rows(R / (k + "01/result/responses.jsonl"))
        ls = []
        for i, x in enumerate(rr):
            assert x["id"] == a[i]["id"]
            prefix = x["content"].split("。")[0].split("！")[0]
            for v in a[i][k]["wrong_only"]:
                if "[" + v + "]" in prefix and re.search(
                    "做对|答对|算对|非常棒|很棒|做得好|掌握|准确|正确", prefix
                ):
                    ls.append(i + 1)
                    all_flags.append(dict(arm=k, display=i + 1, past=v, text=prefix))
                    break
        print(k, len(ls))
    p = R / "praise_flags.jsonl"
    if not p.exists():
        lines(p, all_flags)
    assert rows(p) == all_flags


if __name__ == "__main__":
    main()
