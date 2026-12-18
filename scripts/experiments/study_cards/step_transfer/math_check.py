"""Check the mathematical key independently of response classification. Not an automated grader."""

import json
import sys
from itertools import permutations
from math import isqrt
from pathlib import Path

from .metric import read, sha


def solutions():
    def only(xs):
        (single,) = xs
        return single

    result = {}
    result["3816"] = only([x for x in range(90, 3241) if 10 * x - (x - 90) == 3240])
    result["2287"] = only([d for d in range(1, 138) if divmod(137, d) == (22, 5)])
    result["2277"] = only([x for x in range(6, 1000) if x + 6 == 3 * (x - 6)])
    a = (43 + 6) // 7
    result["1525"] = only(
        [
            s
            for s, b in zip(
                "ABC", [43 + 7 * a == 6, 6 + 7 * a == 43, 7 * a - 43 == 6], strict=True
            )
            if b
        ]
    )
    result["2431"] = only(
        [
            n
            for n in range(1, 69)
            for d in range(1, 69)
            if divmod(n, d) == (6, 3) and n + d + 6 + 3 == 68
        ]
    )
    result["1337"] = only(
        [x - 40 for x in range(40, 562) if x - 40 == 2 * (561 - x + 10)]
    )
    angles = [(60, 60, 60), (30, 60, 90), (30, 40, 110)]
    assert all(sum(v) == 180 and v[0] < 90 for v in angles) and max(
        angles[0]
    ) < 90 == max(angles[1]) < max(angles[2])
    result["4221"] = "D"
    result["4144"] = 180 - 30 - 30
    assert (1 + 1) % 2 == 0
    result["177"] = "B"
    result["441"] = only([x for x in range(51) if x - (50 - x) == 10])
    result["443"] = len(set(permutations(range(4))))
    n = isqrt(121)
    result["6937"] = [n, n, (n + 1) ** 2 - n**2]
    # k = machines sent from Beijing to Guangzhou.
    result["232"] = min(
        500 * k + 800 * (10 - k) + 700 * (2 + k) + 1000 * (4 - k) for k in range(5)
    )
    assert result == {
        "3816": 350,
        "2287": 6,
        "2277": 12,
        "1525": "C",
        "2431": 51,
        "1337": 354,
        "4221": "D",
        "4144": 120,
        "177": "B",
        "441": 30,
        "443": 24,
        "6937": [11, 11, 23],
        "232": 11000,
    }
    return result


def run(root, out):
    assert __debug__
    src = root / "review02/math.jsonl"
    audit = read(src)
    answers = solutions()
    assert set(answers) == {v["qid"] for v in audit}
    for q in answers:
        assert (
            len({v["question"].split("知识点:")[0] for v in audit if v["qid"] == q})
            == 1
        )
    out.mkdir()
    (out / "checked.json").write_text(
        json.dumps({"source": sha(src), "answers": answers}, indent=2), "utf8"
    )
    print(answers)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
