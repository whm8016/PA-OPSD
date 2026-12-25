"""Validate and summarize the separately read quotations. Never alter main labels."""
import csv
import json
from .batch import ROOT, read, result, save, sha
from .blind import assignment


def tally():
    path = ROOT / "independent01"
    prompts = ROOT / "blind" / "prompts.json"
    texts = {j["i"]: json.loads(j["messages"][1]["content"]) for j in read(prompts)}
    data = []
    for label, start, stop in [("a", 1, 44), ("b", 44, 87), ("c", 87, 129)]:
        records = read(path / f"review_{label}.json")
        if sorted(x["i"] for x in records) != list(range(start, stop)):
            raise ValueError("incomplete reader coverage")
        for record in records:
            i = record["i"]
            for issue in record["issues"]:
                arm = assignment(record)[issue["arm"]]
                source = texts[i][issue["arm"]][issue["role"]]
                if (issue["tag"] not in ("A", "P") or not issue["quote"].strip()
                        or issue["quote"] not in source or not issue["why"].strip()):
                    raise ValueError((i, issue))
                data.append(dict(i=i, version=arm, **issue))
    return sorted(data, key=lambda x: x["i"])


def summarize():
    path = ROOT / "independent01"
    data = tally()
    labels = {i: result("blind", i) for i in range(1, 129)
              if (ROOT / "blind" / f"{i:03d}.json").exists()}
    with (path / "quotes.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["i", "version", "arm", "role", "tag", "quote", "why"])
        writer.writeheader()
        writer.writerows(data)
    lines = ["# 128 人历史过程与代答的补充审阅", "",
             "发现匿名复核漏掉填空第一问后，三个 Codex Agent 分别看第 1–43、44–86、87–128 人的原始匿名请求。每人两组各含示范和教师备课，只做旁证，不修改文字和原始标签。阅读者曾参与项目，可能认出风格或个例。每人由一位阅读者检查，未做独立人工标注。", "",
             "计数按人，分母均为 128。无据过程含编造旧方法、用时或具体错因。代答检查每个小问和明确选项判断，内部备课也查直接给出的所求值。原匿名复核对仅供内部验算的答案有豁免，备课的口径有差别。只用连续原句和判读理由做核对，未命中仍可能有漏检。", "",
             "|版本|材料|风险|补查发现|原盲审|两边都标出|仅补查|仅原盲审|",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    stats = {}
    for arm, name in [("auto", "自动"), ("ref", "逐条")]:
        for role, title in [("demo", "示范"), ("notes", "备课")]:
            for tag, metric in [("P", "无据过程"), ("A", "代答")]:
                extra = {d["i"] for d in data if d["version"] == arm and d["role"] == role and d["tag"] == tag}
                prior = {i for i, r in labels.items() if r[arm][role][tag]}
                stats[f"{arm}_{role}_{tag}"] = dict(extra=sorted(extra), blind=sorted(prior))
                lines.append(f"|{name}|{title}|{metric}|{len(extra)}|{len(prior)}|{len(extra&prior)}|{len(extra-prior)}|{len(prior-extra)}|")
    if len(labels) != 128:
        lines.append(f"\n补查覆盖全部 128 人。北邮的有效配对判定为 {len(labels)} 人，缺失记录无任何肯定标签。\n")
    rows = read(ROOT / "rows.json")
    group = [r for r in rows if "的倍" in r["question"].split("知识点:")[0]]
    ids = {r["i"] for r in group}
    auto = ids.intersection(stats["auto_demo_A"]["extra"])
    ref = ids.intersection(stats["ref_demo_A"]["extra"])
    lines.extend(["", "## 多问填空中的答案泄露", "",
                  f"题面出现“的倍”空缺的共有 {len(ids)} 人，涉及 {len({r['qid'] for r in group})} 道题。"
                  f"补查在其中 {len(auto)} 份自动示范、{len(ref)} 份逐条示范中标记了代答。"
                  "包括直接给倍数、写出倒数、给出等价份数或把倍数和余数直接代入算式。只做字面模式匹配会漏掉这些变体。这个子组是看过错例后补查的，不能外推成所有题型的发生率。", "",
                  "同一学生的对照可见[第 8 人](../analysis01/逐人对照.html#p8)。自动示范已经删掉没有依据的全班难度和连续成功记录，但把第一问要填的倍数说了出来。逐条版把错误减数看作一份，问补回一个零后相当于几份。", "",
                  "## 原句和判读依据", ""])
    for item in data:
        arm = "自动" if item["version"] == "auto" else "逐条"
        role = "示范" if item["role"] == "demo" else "备课"
        lines.append(f"- [第 {item['i']} 人](../analysis01/逐人对照.html#p{item['i']}) {arm}{role}写道「{item['quote']}」。{item['why']}")
    (path / "补查.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    save(path / "stats.json", stats)
    save(path / "verified.json", {f.name: sha(f) for f in path.iterdir() if f.is_file()})


if __name__ == "__main__":
    summarize()
