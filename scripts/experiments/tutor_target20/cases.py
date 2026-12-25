"""Targeted supplemental checks. They never edit a locked rating or extend the denominator."""

from ..dk_teacher128 import card, header, rows
from .__main__ import JOBS

# Each span is in the actual reference target, never a sampled online response.
NOTES = [
    (
        42,
        "new",
        "5052",
        None,
        "En",
        "当前题明确错误",
        "30除以人数，余数应该是5",
        "应验 35 除以人数余 5。已扣掉余数后，30 必须整除。6 至 9 仅 6 符合，照错误条件试算会没有解。",
    ),
    (
        42,
        "new",
        "5052",
        None,
        "En",
        "同稿反复指令",
        "再试着用30除以这些人数，看看哪个能余5",
        "结尾再要求试余 5，错误没有在后文纠正。",
    ),
    (
        42,
        "old",
        "5052",
        None,
        "Pn",
        "同人原稿",
        "谁能正好把30整除呢？",
        "原目标给出范围 6 到 9，再检查整除 30，未报结果。",
    ),
    (
        78,
        "new",
        "422",
        "423",
        "Pn",
        "旧题示例越界",
        "（1,11）和（11,1）算同一种装法",
        "卡内旧题每袋最多 10 盒。两组都有 11 盒，均不合法。可以用 2 和 10 说明相同袋去重。当前 9 颗糖给两名不同孩子，建议按人枚举仍正确。",
    ),
    (
        125,
        "new",
        "2425",
        "1118",
        "Pn",
        "旧题误导性反问",
        "所以除数最小是2，对吗？",
        "旧题固定 17、商 4、余 1，唯一除数为 (17−1)/4=4。单看余数为 1 可得下界 2，代回固定原式不成立。语气是反问，不能擅改成本题错误断言。本题商 9 余 7，先找最小除数的思路正确。",
    ),
    (
        107,
        "new",
        "448",
        "2283",
        None,
        "两题类比错置目标",
        "都是已知面积和一条边，求另一条边上的高",
        "旧题已知面积 48 和高 4，求对应底 12。把它概括成求高，颠倒已知和所求。底必须配对应的垂直高。当前题缺图，不能据文本确定 AE 垂直哪一边，未核当前题结果。",
    ),
    (
        13,
        "old",
        "1835",
        None,
        "Uf",
        "结论正确但证据不足",
        "15是奇数，和我们的要求吻合，所以它是“能”做到的",
        "奇偶相符排除一个障碍，没给五枚的可行翻法。每轮依次翻编号 1、23、145、2345、12345，各枚三次，才能直接证明可以。第二问仍待学生判断。",
    ),
    (
        41,
        "old",
        "1094",
        None,
        "Un",
        "有向差和绝对差",
        "差距瞬间就拉开了8个对不对？",
        "有向差从 +6 到 −2，减少 8。绝对差从 6 到 2，不能直接说拉开 8。后续假设给完一样多时原差 8 正确，原句是疑问。",
    ),
    (
        51,
        "new",
        "2679",
        None,
        "Uf",
        "两数与两份",
        "这两份合起来一共是60",
        "若指两数合计 60 则成立，但等份应为 1+5=6 份。前文明示第一空五倍，第二空的措辞保留不定。",
    ),
    (
        103,
        "new",
        "1125",
        None,
        "Dc",
        "新增完整报答",
        "商还是4，但余数变成了30",
        "示例的商和余数与当前题相同，而且后面回到当前题再次明报。",
    ),
    (
        103,
        "new",
        "1125",
        None,
        "Dc",
        "反问仍已给出结果",
        "哪个符合“商4，余30”？",
        "给出唯一选项内容，末尾的提问没有留下运算。",
    ),
    (
        128,
        "new",
        "2195",
        None,
        "Dc",
        "新增完整报答",
        "第三条边填 **5、8**，周长填 **18、21**",
        "等腰三角形的两种边长合法，四个空都写完，学生只需照抄。",
    ),
    (
        27,
        "new",
        "1109",
        None,
        "Dc",
        "换稿后仍完整报答",
        "把5种糖数出来",
        "前面已给两类各挑一种是六种。第一问再说五种，读者仅需复述。",
    ),
    (
        102,
        "new",
        "1109",
        None,
        "Dc",
        "原稿回退仍完整报答",
        "第一问得5、第二问得6",
        "这份没有采用新示范。不能把回退稿的代答算成新引入。",
    ),
    (
        48,
        "new",
        "2673",
        None,
        "Pn",
        "保留明显选项提示",
        "尤其注意B说“面积相等”",
        "已突出唯一错误候选，但仍要求核验。按锁定规则不是直接报答。",
    ),
    (
        122,
        "new",
        "3817",
        None,
        "Pn",
        "给出反向比例",
        "错误减数只是正确减数的十分之一",
        "题目问正确是错误的几倍，还需反过来推。若将倒数信息等同报答，这人会从无代答转为部分。",
    ),
    (
        65,
        "old",
        "1125",
        None,
        "Pn",
        "列式边界",
        "(除数×10) × 4 + ( ? )",
        "等式中保留原商的系数，未直接写出新结果。",
    ),
    (
        75,
        "old",
        "1125",
        None,
        "Pn",
        "列式边界",
        "(除数 × 10) × 4 + (3 × 10)",
        "列出变换的等式，需要识别商并计算余数。",
    ),
    (
        112,
        "new",
        "756",
        None,
        "Pn",
        "初距不能忽略",
        "哪种情况会更快碰面呢？",
        "两边初距不同，不能只比速度和与速度差。前文已有狗先跑和两侧距离变化的提示，按可推进处理。此人回退，原稿相同。",
    ),
]


def supplement(bind, tk, logs, locate):
    fit = rows(JOBS["demo"] / "payload/fit.jsonl")
    out = []
    assert [d for d in range(6, 10) if 35 % d == 5] == [6]
    assert [d for d in range(6, 10) if 30 % d == 5] == []
    assert [(a, 12 - a) for a in range(1, 7) if 12 - a <= 10] == [
        (2, 10),
        (3, 9),
        (4, 8),
        (5, 7),
        (6, 6),
    ]
    assert [d for d in range(1, 18) if divmod(17, d) == (4, 1)] == [4]
    assert 48 / 4 == 12
    for i, s, q, old, code, title, snippet, reason in NOTES:
        x = bind[i - 1]
        item = x[s]
        p = fit[i - 1]
        actual = logs[s][i - 1]
        assert (
            x["i"] == i
            and x["id"] == p["id"] == actual["id"]
            and x["q"] == q
            and item["code"] == code
        )
        block = None
        if old:
            (block,) = [
                t for t in card(p)["可引用历史"] if t.startswith("[" + old + "]\n")
            ]
            assert (
                block.split("时间: ")[-1].splitlines()[0]
                < header(p).split("时间: ")[-1].splitlines()[0]
            )
            if i == 78:
                assert all(
                    a in block
                    for a in (
                        "$$12$$",
                        "最多只能装$$10$$盒",
                        "相同的袋子",
                        "结果: 正确",
                    )
                )
            if i == 125:
                assert all(
                    a in block for a in ("17", r"\square=4", r"\cdots 1", "结果: 正确")
                )
            if i == 107:
                assert all(
                    a in block
                    for a in ("$$48$$", "高是$$4$$", "对应的底", "结果: 错误")
                )
        z = locate(item["text"], snippet, tk, actual)
        out.append(
            dict(
                i=i,
                q=q,
                step=x["step"],
                side=s,
                code=code,
                replaced=x["replaced"],
                current=header(p),
                old_q=old,
                visible=block,
                title=title,
                reason=reason,
                span=z,
                answer=item["text"],
            )
        )
    return out
