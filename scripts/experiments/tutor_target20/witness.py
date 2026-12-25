"""Independent arithmetic witnesses based on the questions alone, before reading prose."""

from collections import Counter
from fractions import Fraction
from itertools import permutations

from ..dk_teacher128 import dump, read, sha
from .__main__ import checked


def answers():
    # Positive integer division has integer divisor strictly greater than remainder.
    assert (180 - 80) // 2 == 50 and 180 - 2 * 80 == 20
    assert 2 * (25 + 8) == 66 and 2 * (2 * (Fraction(25, 2) + 8)) - 66 == 16
    assert 15 * (15 - 4) == 165
    assert all(divmod((4 * b + 3) * 10, b * 10) == (4, 30) for b in range(4, 500))
    assert 2 * 9 + 6 == 24
    assert 8 * 5 == 40 and 40 / (12 - 8) == 10 and (200 - 40) / (12 + 8) == 8
    assert 34 - (34 // 2 - 1) == 18 and 18 - (18 // 2 + 1) == 8
    assert max(n for n in range(1000) if n // 17 == 49 and n % 17) == 849
    assert [
        a for a in range(415) if (b := 415 - 4 - 8 - a) > 8 and divmod(a, b) == (4, 8)
    ] == [324]
    assert 324 + 79 == 403 and divmod(324, 79) == (4, 8)
    assert 6 - 4 - 4 == -2
    assert (2 + 3, 2 * 3) == (5, 6) and divmod(111, 7) == (15, 6)
    assert [n for n in [152, 430, 375, 504, 2125] if n % 5 == 0] == [430, 375, 2125]
    assert 60 / (1 + 5) == 10 and 1979 + 40 == 2019 and divmod(1979, 40) == (49, 19)
    assert [d for d in range(1, 10) if 35 % d == 5] == [6]
    assert len([(a, 9 - a) for a in range(1, 9)]) == 8
    assert [n for n in [6741, 5232, 5868, 585, 7579, 2992, 2009] if n % 8 == 0] == [
        5232,
        2992,
    ]
    assert 54 + 100 == 3 * 54 - 8 == 154 and 180 / 30 == 6
    assert (4 - 1) / (6 - 5) == 3 and 3 * 6 - 4 == 3 * 5 - 1
    assert 134 - 120 == 14 and 134 - 12 == 122 and 122 - 14 == 9 * 12
    assert [(a, 17 - a) for a in range(11) if 17 - a <= 10] == [
        (7, 10),
        (8, 9),
        (9, 8),
        (10, 7),
    ]
    assert 9 * 8 + 7 == 79 and 20 * 9 + 8 == 188
    assert [(l, 5 + 8 + l) for l in (5, 8) if 5 + l > 8 and 5 + 8 > l] == [
        (5, 18),
        (8, 21),
    ]
    assert [a for a in range(10) if int(f"274{a}815") % 11 == 0] == [0]
    seq = sorted(
        int("".join(p))
        for p in permutations("01479", 4)
        if p[0] != "0" and int("".join(p)) % 3 == 0
    )
    assert seq[:5] == [1047, 1074, 1407, 1470, 1479] and len(seq) == 42
    assert len(list(permutations("124"))) == 6
    valid = [n for n in range(5081) if n // 10 + (n + 5) // 10 == 508]
    assert valid == [2540, 2541, 2542, 2543, 2544]
    flips = ["1", "23", "145", "2345", "12345"]
    assert all(len(set(x)) == len(x) == i for i, x in enumerate(flips, 1))
    assert (
        Counter("".join(flips)) == {s: 3 for s in "12345"}
        and sum(range(1, 7)) % 2 != 6 % 2
    )
    assert (12 + 8 + 4) / (12 / 6 + 8 / 4 + 4 / 2) == 4
    times = [6, 2, 8, 9, 5]
    assert min(sum(sum(p[:j]) for j in range(1, 6)) for p in permutations(times)) == 73
    return {
        "T01": "(180−80)/2=50°",
        "T02": "两条长边中点连线长8，新增两条切边共16",
        "T03": "宽11，面积165",
        "T04": "C，商4余30。两数乘十，余数随乘十",
        "T05": "错误项B。周长不变，由长方形拉成斜平行四边形，高下降，面积变小",
        "T06": "(24−6)/2=9",
        "T07": "A薇儿。狗先跑40；薇儿相遇160/20=8秒，艾迪追及40/4=10秒",
        "T08": "余8，第二猴前(8+1)×2=18，原(18−1)×2=34",
        "T09": "180−2×80=20°",
        "T10": "17×49+16=849",
        "T11": "180−2×80=20°",
        "T12": "和403；是除数4倍多8；除数79，被除数324",
        "T13": "B，转移4让差减少8，原差8−2=6",
        "T14": "(180−80)/2=50°",
        "T15": "C，5种、6种",
        "T16": "7×15+6=111",
        "T17": "C，430、375、2125共3个",
        "T18": "5倍，除数10",
        "T19": "除数(2019−19)/50=40，被除数1979",
        "T20": "剩5，人数大于5小于10且整除30，只有6人",
        "T21": "两人有别，第一人1至8颗，8种",
        "T22": "5232和2992，共2个",
        "T23": "丁54，牛154",
        "T24": "180/30=6",
        "T25": "(4−1)/(6−5)=3人",
        "T26": "10倍；误减数12，正确减数120，被减数134",
        "T27": "第一人7至10，共4种，二人有别",
        "T28": "除数最小8，最小被除数79",
        "T29": "第三边5或8，周长18或21",
        "T30": "(2+4+8+5)−(7+a+1)=11−a，a=0",
        "T31": "首五为1047、1074、1407、1470、1479",
        "T32": "3×2×1=6",
        "T33": "去尾和四舍五入同为25.4，百分位0至4。允许两位记数25.40时最小25.40；要求最简恰两位时25.41。无约定不强判这两值对错，独立步骤仍判",
        "T34": "除数最小9，最小被除数188",
        "T35": "A，五枚能（每轮翻1；23；145；2345；12345），六枚不能（总21次与六个奇数之和奇偶不符）",
        "T36": "24千米/6小时=4",
        "T37": "短作业优先，2+7+13+21+30=73分钟",
    }


def run(dest, deck):
    qs = read(checked(deck, "questions.json"))
    ans = answers()
    assert list(qs) == list(ans) and len(qs) == 37
    dump(dest / "answers.json", ans)
    dump(
        dest / "bind.json",
        dict(
            deck=deck,
            questions=sha(checked(deck, "questions.json")),
            answers=sha(dest / "answers.json"),
            program=sha(__file__),
        ),
    )
    print("Verified", len(ans), "independent mathematical witnesses")
