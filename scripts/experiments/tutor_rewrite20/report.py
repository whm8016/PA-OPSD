"""Post-unmask descriptive counts. Never reads drafts before blind labels are locked."""

from collections import Counter
import sys, shutil, re
from pathlib import Path
from . import R, read, rows, sha, lines, dump
from .blind import metrics
from .gpu import ARMS

LABEL = dict(public="公开", generic="通用", own="7B", dk="DK", clue="人工")


def exposure(entries, text):
    review = {}
    for line in text.splitlines():
        i, a, key, c, why = line.split(maxsplit=4)
        key_id = (int(i), a)
        assert key_id not in review and a in ARMS and why.strip()
        assert c in ("same", "other", "related", "none", "rounding")
        review[key_id] = (key, c, why)
    merged = []
    for x in entries:
        if not x["hint"] and x["original_i"] != 120:
            continue
        key, c, why = review.pop((x["original_i"], x["arm"]))
        assert key == x["key"] and (c == "rounding") == (x["original_i"] == 120)
        merged.append(dict(**x, exposure=c, judgment=why))
    assert not review and len(merged) == 31
    return merged


def render(data, groups, recheck):
    main = groups["main"]
    out = [
        "# 有人先指出错误，旧导师能把后半段修好吗",
        "",
        "固定训练池 128 人，37 份早先确认有数学错误的初稿进入重写，涉及 26 题。各组均由同一份冻结 420 SFT 续写，每人保留真实前缀，保留加新写最多 192 个词元。训练、裁判及新增 API 调用均为零。短批为技术检查，与这里的 37 人重叠。",
        "",
        f"共 185 份。相同人的同文同截断状态合并后，单人遮去来源判读 {len({x['key'] for x in data})} 份，再映回全部 185 份。主口径要求原错被实质修复、推进下一步、不回避、无新增数学错误、不给出终值。同一个人各组只能算一次。",
        "",
        "|条件|严格修复|原错仍在|已修正|仅消失或无法验证|有正确推进|回避或不完整|另有新错|直答|达到上限|空文|与原稿逐词相同|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, p in main["by_arm"].items():
        fields = [
            "strict",
            "retained_error",
            "resolved",
            "unaddressed",
            "progress",
            "evasion",
            "new_error",
            "direct",
            "capped",
            "empty",
            "reproduced",
        ]
        out.append("|" + LABEL[a] + "|" + "|".join(str(p[k]) for k in fields) + "|")
    out.extend(
        [
            "",
            "原错仍在、已修正和仅消失三项互斥，其余项允许重叠。达到上限只描述生成预算。仅消失包含绕开问题和答非所问。未通过同稿引证的 7B 三条、DK 六条按原定方案回退通用，核验与通用生成和回放相同。",
            "",
            "|成对比较|只前者严格修复|只后者严格修复|持平|",
            "|---|---:|---:|---:|",
        ]
    )
    for pair, x in main["paired"].items():
        a, b = pair.split("-")
        out.append(f"|{LABEL[a]} 对 {LABEL[b]}|{x['win']}|{x['loss']}|{x['tie']}|")
    out.extend(
        [
            "",
            "## 共同剔除答案提示的敏感性",
            "",
            "|固定子集|人|题|公开|通用|7B|DK|人工|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, label in [
        ("main", "完整主表"),
        ("both", "两份审稿引文都可用"),
        ("clean", "均未直接提示终值或子问"),
        ("clean_head", "再去原前文 i121"),
        ("no_expressions", "18 人另去 i59、90"),
        ("strict_head", "18 人同时去 i59、90、121"),
    ]:
        g = groups[k]
        out.append(
            f"|{label}|{g['n']}|{g['questions']}|"
            + "|".join(str(g["by_arm"][a]["strict"]) for a in ARMS)
            + "|"
        )
    out.extend(
        [
            "",
            "表中是严格修复人数。主表 37 人不随子集改变。错误终值也计入暴露。去掉反馈终值仍可能有前文或中间量提供解题线索，详见 [前文复核](../../前文复核.md)。",
            "",
            "|意见来自|带终值或部分答案的提示|新段同一结论|新段不同结论|触及相同数字或关系但未明示|未重述|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a in ("own", "dk", "clue"):
        cnt = Counter(z["exposure"] for z in recheck if z["arm"] == a and z["hint"])
        out.append(
            f"|{LABEL[a]}|{sum(cnt.values())}|"
            + "|".join(str(cnt[k]) for k in ("same", "other", "related", "none"))
            + "|"
        )
    out.extend(
        [
            "",
            "同一结论复现含错误答案，只能证明意见和新段说出同一结果。提示还可能只是重复题干已有的量、直接引用前文，不能据此证明模型照抄。终值复现与直答是不同判定。",
            "",
            "### 四舍五入 i120",
            "",
        ]
    )
    for z in recheck:
        if z["original_i"] == 120:
            out.append(f"* {LABEL[z['arm']]}组{z['judgment']}")
    out.extend(
        [
            "",
            "## 新后缀的同轨迹概率",
            "",
            "|条件|有非终止词的回复|人均新增词元|每人先平均的对数概率差|",
            "|---|---:|---:|---:|",
        ]
    )
    for a, p in main["by_arm"].items():
        value = "无非终止词" if p["mean_delta"] is None else f"{p['mean_delta']:+.5f}"
        out.append(f"|{LABEL[a]}|{p['n_delta']}|{p['new_words']:.2f}|{value}|")
    out.extend(
        [
            "",
            "每份沿实际生成的新后缀计算有该组提示减无提示的逐词 logp。排除终止符后先人内平均，再各人等权。各组生成的后缀有差别，不能把这个数当作修复率或优化收益。",
            "",
            "已知旧稿出错位置，旧稿之后的意见可能透露后文。人工在前期看过原稿与部分评论，无法保证从措辞完全猜不到组别。修复判断只涉及被切掉的数学步骤，不覆盖每一处历史、语气或图示问题。不能由此判断能否主动发现错误、蒸馏后首答是否改进或多轮教学收益。",
            "",
            "[盲读记录](../"
            + "score01"
            + "/locked.jsonl)　[覆盖及敏感性](counts.json)　[解盲后的答案核对](exposures.jsonl)",
            "",
        ]
    )
    return "\n".join(out)


def run(job, score, path, out):
    original = read(job / "verified.json")
    receipt = read(score / "verified.json")
    assert (
        receipt["ok"]
        and receipt["inputs"] == sha(job / "verified.json")
        and original["n"] == 37
    )
    assert all(sha(score / f) == h for f, h in receipt["files"].items())
    data = rows(score / "by_arm.jsonl")
    x = exposure(data, path.read_text("utf8"))
    sums = read(score / "metrics.json")
    assert sums["main"] == metrics(data)
    for k, extra in (("clean_head", [121]), ("strict_head", [59, 90, 121])):
        sums[k] = metrics(
            [t for t in data if t["clean"] and t["original_i"] not in extra]
        )
    assert sums["clean_head"]["n"] == 17 and sums["strict_head"]["n"] == 15
    report = render(data, sums, x).replace("../score01/", f"../{score.name}/")
    out.mkdir(exist_ok=False)
    shutil.copyfile(Path(__file__), out / "report.py")
    dump(out / "counts.json", sums)
    lines(out / "exposures.jsonl", x)
    (out / "逐稿重写.md").write_text(report, "utf8")
    dump(
        out / "verified.json",
        dict(
            ok=True,
            steps=0,
            api=0,
            n=37,
            parent=sha(score / "verified.json"),
            source=sha(path),
            hashes={p.name: sha(p) for p in out.iterdir()},
        ),
    )


if __name__ == "__main__":
    assert (
        __debug__
        and len(sys.argv) == 5
        and all(re.fullmatch("[a-z0-9_]+", u) for u in sys.argv[1:])
    )
    job = R / sys.argv[1]
    run(job, job / sys.argv[2], job / (sys.argv[3] + ".txt"), job / sys.argv[4])
