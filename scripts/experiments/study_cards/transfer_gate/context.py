"""Predict the type of demand in the present question and its novelty for this learner."""

import re
from functools import lru_cache
from itertools import pairwise

import numpy as np

from ..harness.features import fields, packet, shared

P, T = "Procedural Error", "Transfer Deficit"
CUES = (
    r"买|卖|送|交给|放入|分给|拿|换|付|获|赚|剩|运走|走了|出发|参加|家里|开始|后来|遇|看见|准备|需要",
    r"叔叔|同学|班|年级|老师|爸爸|妈妈|哥|姐|弟|妹|同伴|人|小[\u4e00-\u9fff]|学校|公园|工厂|超市|商店|家|运动|条路|街|辆|车|站|公司|商场|朋友",
    r"瓶|元|角钱|斤|千克|公斤|吨|小时|分钟|秒|天|周末|名|张|只|位|枚|袋|盒|支|棵|本|颗|辆|座|排|间|套|桶|头",
    r"问|几|多少|多少种|怎样|如何|怎么办|能否|可以|可能|不同|为什么|选择|方案|描述|现象|判断|对的|正确|错误|说法|不对",
    r"如果|若|假如|那么|至少|至多|最多|最少|不超过|不能|只能|限制|要求|任意|必须|恰好|正好|刚好|已知|每|不同|相同|分别|同时|只有|只能",
    r"算式|结果|计算|等于|得数|的值|简便|简算|求值|方程|解出|乘积|平均数|余数|除数|相除|自然数|数字|小数|整数|倍数|分数|约数|质数|因数",
    r"面积|周长|三角形|正方形|长方形|梯形|平行|直角|垂直|四边形|边长|阴影|图形|角度|直线|长为|半径|直径|对称",
    r"扩大|减少|增加|变化|改变|缩小|原来|现在|多了|少了|多出|相差|比|还剩|快|慢|相向|相反",
    r"小时|千米|平方|公里|厘米|米|分米|秒|公顷|毫升|立方",
    r"应用题|综合与实践|游戏|生活|测量|行程|实践|实际|情境|现实|推理|逻辑|模型|路线|方案|问题解决",
    r"运算|计算|简算|公式|基础|识别|求解|图形认知|概念|代数|数论|求值",
)
PAT = [re.compile(c) for c in CUES]


@lru_cache(maxsize=18000)
def shape(body, tags):
    # Eliminate embedded item IDs before computing lengths, numbers and word features.
    body = re.sub(r"question_\d+-image_\d+", "插图", body)
    body = re.split(r"\n[AＡ][:：]", body)[0].replace("$", "")
    multi = int("单选:" in body or "多选:" in body)
    body = re.sub("^(单选|多选|判断|填空|解答)[:：]\\s*", "", body)
    body = re.sub(r"\\(times|div|cdot|frac|times|pm|leq|geq)", "+", body)
    zh = re.findall(r"[\u4e00-\u9fff]", body)
    n = len(re.findall(r"\d+(?:\.\d+)?", body))
    ops = len(re.findall(r"[-+×÷=<>*/]", body))
    caps = len(re.findall("[A-Z]", body))
    cnt = [len(p.findall(body if i < 9 else " ".join(tags))) for i, p in enumerate(PAT)]
    stories = sum(cnt[:3])
    math = sum(cnt[5:7]) + ops
    vals = [
        *np.log1p(cnt),
        np.log1p(len(zh)),
        np.log1p(n),
        np.log1p(ops),
        np.log1p(caps),
        multi,
        int("插图" in body),
        len(tags),
        len(zh) / (len(body) + 1),
        int(n == 0),
        np.log1p(stories) - np.log1p(math),
        int(stories > 0),
        int(stories >= 2),
        int(math == 0),
        np.log1p(len(zh) / (n + ops + 1)),
        np.log1p(len(re.findall("，|、|；|。|．", body))),
    ]
    return (
        np.array(vals, float),
        set(pairwise(zh)),
        {i for i, c in enumerate(cnt[:9]) if c},
        stories > 0,
    )


def parts(t, h):
    return shape(t.split("\n", 1)[1].split("\n知识点:")[0], tuple(h["concepts"]))


def encode(row):
    cur, hist = packet.tb.cc.unpack({"messages": row["messages"][:2]})
    c = fields(cur)
    txt, words, kinds, story = parts(cur, c)
    tags = set(c["concepts"])
    past = []
    for text in hist:
        h = fields(text)
        if h["date"] > c["date"]:
            raise ValueError("future interaction")
        if (
            h["date"] == c["date"]
            or h["qid"] == c["qid"]
            or h["result"] not in ("正确", "错误")
        ):
            continue
        t = set(h["concepts"])
        if not t & tags:
            continue
        style, w, k, s = parts(text, h)
        age = (c["date"] - h["date"]).total_seconds() / 86400
        past.append(
            [
                int(h["result"] == "正确"),
                shared(tags, t),
                shared(words, w),
                shared(kinds, k),
                1 / (1 + np.mean(abs(txt - style))),
                int(story == s),
                1 / (1 + age),
                int(bool(s)),
            ]
        )
    z = np.array(past).reshape(-1, 8)
    history = []
    for right in (1, 0):
        items = z[z[:, 0] == right, 1:]
        history.extend(
            [
                np.log1p(len(items)),
                *items.max(axis=0, initial=0),
                *(items.sum(axis=0) / max(1, len(items))),
            ]
        )
    successes = z[z[:, 0] == 1]
    history.extend(
        [
            (len(successes) + 1) / (len(z) + 2),
            np.log1p(sum(successes[:, 1] > 0.5)),
            np.log1p(sum(successes[:, 2] > 0.1)),
            float(story and not successes[:, 7].any()),
            float(story and len(successes) > 0 and not successes[:, 7].any()),
        ]
    )
    return txt, np.array(history)
