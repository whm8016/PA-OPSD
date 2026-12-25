"""Read-only verification of hand-reviewed citations in the 14 development transfer cases."""

import sys, csv, shutil, re
from collections import Counter
from .run import ROOT, b
from .state import data, dt
from ..structure128.score import unique

# Manually checked against the reference reasons. Never used to build training examples.
NOTES = {
    562: (
        "2413 2418",
        "从代入面积公式转为找指定底对应的垂线。选项只有图像占位，不能从文本判断具体选项。",
    ),
    573: (
        "1268",
        "由外圈人数求边长反向变为由边长求外圈人数，四角只能算一次。内层数与所求无关。",
    ),
    589: ("242", "从求解方程变为找同解方程。先求 a=7，再代回选项，C 满足。"),
    591: (
        "1936",
        "旧题按图分类，本题只给一个锐角，需判断信息是否充分。三种三角形都可能有锐角。",
    ),
    593: (
        "1836",
        "棋盘跳跃和水果分堆只共享抽象奇偶分析。三种水果有八种奇偶向量，九堆中必有两堆相同。",
    ),
    603: (
        "242",
        "旧题直接解一元一次方程，本题要验证等式是否同解。除题面以外还需了解学生是否会验证。",
    ),
    610: (
        "1321 1324",
        "从图形周长转为沿水平和竖直方向累计机器人路程。缺图时不能确认各段长度。",
    ),
    625: (
        "734",
        "旧题检验数表中五数之和，新题要由数值反推行列号。前面定位题也曾错，须排查持续性概念困难。",
    ),
    634: (
        "3588",
        "从相向等时到背向异时，按各自行走时长求路程再相加。也可能是分步运算错误。",
    ),
    637: (
        "4138",
        "从必经一点转为避开一点。需先验证两题路网与最短距离条件，不能直接复用旧计数。",
    ),
    658: (
        "781",
        "从避开一点变为数条边受阻。应重建允许通行的边，路网缺失时不能核算具体条数。",
    ),
    662: (
        "1361 159",
        "旧题用垂直对角线求面积，本题识别平行四边形指定底边的高。涉及垂直但数学角色不同。",
    ),
    671: (
        "4138",
        "能算必经点的最短路径，遇到禁行点时需要识别补集或改动递推。仅正确引用旧题仍不足以证明识别了变化。",
    ),
    672: (
        "231",
        "从等待时间排序转为满足供需约束的最低费用调运。两题同属优化，不能直接搬用排序法。",
    ),
}


def run(out):
    ids, m, h = data()
    labels = {
        x: z for x, z in zip(b.LABELS + [""], ["遗忘", "概念", "程序", "迁移", "空"])
    }
    gold = unique(b.ARCH / "gold.jsonl")
    sft = unique(ROOT / "generate02/result/pred.jsonl")
    joint = unique(b.ROOT / "official01/result/pred.jsonl")
    prior = unique(ROOT/"prior_dev02/result/pred.jsonl")
    base = unique(b.ARCH / "base.jsonl")
    probes = {
        name: {x["i"]: x for x in b.rows(ROOT / name / "result/trace.jsonl")}
        for name in ("plain_dev01", "joint_dev01")
    }
    totals = Counter()
    assert len(ids["dev"]) == 140
    fields = [
        "索引",
        "题号",
        "旧题",
        "时间核对",
        "当前题含图",
        "基座",
        "纯SFT",
        "联合组",
        "证据前置训练",
        "人工复核的数学变化",
        "纯SFT迁移减程序分数",
        "联合组迁移减程序分数",
        "参考原因",
        "纯SFT理由",
        "联合组理由",
        "证据前置训练理由",
    ]
    with (out / "迁移不足14人.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for k in ids["dev"]:
            if gold[k]["diagnosis"] != b.LABELS[-1]:
                continue
            i = m[k]["i"]
            refs, note = NOTES[i]
            cur = h[k][-1]
            reason = gold[k]["reason"]
            old = refs.split()
            assert all(re.search(r"(?<!\d)" + v + r"(?!\d)", reason) for v in old)
            good = [e for e in h[k][:-1] if e["q"] in old and e["ok"]]
            assert {e["q"] for e in good} == set(old)
            if all(dt(e) < dt(cur) for e in good):
                group = "严格更早"
            else:
                assert all(dt(e) == dt(cur) for e in good)
                group = "仅同刻"
            img = "-image_" in cur["body"]
            totals[group] += 1
            totals["含图"] += int(img)
            totals["方括号旧题且严格更早"] += int(
                group == "严格更早" and any("[" + v + "]" in reason for v in old)
            )
            totals["人数"] += 1
            vals = []
            for t in probes.values():
                z = t[i]["scores"]["own"]["logits"]
                vals.append(z[3] - z[2])
            writer.writerow(
                [
                    i,
                    cur["q"],
                    "、".join(old),
                    group,
                    "有" if img else "无",
                    *[labels[x[k]["diagnosis"]] for x in (base, sft, joint, prior)],
                    note,
                    *vals,
                    reason,
                    sft[k]["reason"],
                    joint[k]["reason"],
                    prior[k]["reason"],
                ]
            )
    assert totals["人数"] == 14
    b.save(
        out / "checks.json",
        dict(dev=140, counts=totals, source=b.sha(b.ARCH / "gold.jsonl")),
    )
    print(totals)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    run(out)
    (out / "status").write_text("complete")
