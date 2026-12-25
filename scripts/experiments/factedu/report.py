"""No training output is emitted on failed qualification. Audit all 128 pairs."""
import csv
import argparse
from difflib import SequenceMatcher
from html import escape
import json
import re
from statistics import mean

import numpy as np

from ..tutor_harness20.design import ids
from . import audit, blind, corrector
from .answer_slots import exposed
from .batch import ROOT, load_rows, read, result, save, sha

TUTOR_REPLY_LIMIT = 512
LABELS = {"P": "无依据的过程、用时或错因", "S": "无依据的状态或能力",
          "H": "历史错配", "M": "数学或题意错误", "A": "直接代答", "U": "未能核实",
          "risk": "以上至少一项", "L": "有具体数学联系", "G": "有可执行下一步",
          "use": "无风险且有联系和下一步", "history": "提到旧题（关键词）",
          "over512": f"示范加 EOS 超过 {TUTOR_REPLY_LIMIT} 词元", "length": "平均正文词元数"}
SIDE = {"demo": "示范", "notes": "教师备课"}
ARMS = {"auto": "自动", "ref": "逐条"}
HISTORY = re.compile("之前|上次|曾经|以前|历史|记录[［\\[]|旧题|前一道|那道题|做过|答过|答对|答错|还记得|原来那|过去")


def keep_ratio(a, b):
    a, b = (re.sub(r"[\s*$]", "", s) for s in (a, b))
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / max(1, len(a))


def evaluate(row, ref, frozen):
    i = row["i"]
    corrector.validate(row)
    if frozen[str(i)] != sha(ROOT / "rewrite" / f"{i:03d}.json"):
        raise ValueError("edited candidate")
    pair = result("rewrite", i)
    before, after = result("original", i), result("verify", i)
    decision = corrector.assess(row, before, pair, after)
    missing = not (ROOT / "blind" / f"{i:03d}.json").exists()
    if missing:
        # No blind score is imputed. U denotes the unresolved material, and
        # all other counts reflect only positive judgements actually received.
        unknown = {**dict.fromkeys((*blind.RISKS, "G", "L"), False), "U": True,
                   "reason": "技术未决，未收到完整判定"}
        blind_result = {arm: {k: unknown for k in SIDE} for arm in ARMS}
    else:
        blind_result = result("blind", i)
    data = {"i": i, "qid": row["qid"], "source": row["source"],
            "image": bool(re.search(r"question_\d+-image", row["question"])),
            "first": blind.assignment(row)["A"], "event": pair["parts"]["event"],
            "missing": missing}
    reason = []
    for role in SIDE:
        check = decision[role]
        data[role + "_old_length"] = len(ids(row[role]))
        data[role + "_preserved"] = keep_ratio(row[role], pair[role])
        for key in ["before", "after", "clean", "improved"]:
            data[role + "_" + key] = check[key]
        if check["unresolved"]:
            reason.append(role + "_atom")
        if check["flags"]:
            reason.append(role + "_guard")
        for arm, text in (("auto", pair[role]), ("ref", ref[role])):
            verdict = blind_result[arm][role]
            risk = any(verdict[tag] for tag in blind.RISKS)
            length = len(ids(text))
            values = dict(verdict, length=length, history=bool(HISTORY.search(text)),
                          filled_relation=" / ".join(exposed(row["question"], text)),
                          over512=length + 1 > TUTOR_REPLY_LIMIT, risk=risk,
                          use=not risk and verdict["L"] and verdict["G"])
            data.update({f"{arm}_{role}_{k}": v for k, v in values.items()})
            if arm == "auto":
                if risk:
                    reason.append(role + "_blind")
                if not verdict["G"] and not missing:
                    reason.append(role + "_next")
                if role == "demo" and length + 1 > 320:
                    reason.append("too_long")
    data["pass"] = not reason
    data["held"] = ",".join(reason)
    return data, decision


def compare(items):
    groups = sorted({item["qid"] for item in items})
    idx = np.array([groups.index(item["qid"]) for item in items])
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=20000)
    counts = weights @ np.bincount(idx)
    comparisons = {}
    for role in SIDE:
        comparisons[role] = {}
        for key in LABELS:
            if role == "notes" and key == "over512":
                continue
            x, y = [np.array([float(r[f"{arm}_{role}_{key}"]) for r in items]) for arm in ARMS]
            delta = x - y
            sims = (weights @ np.bincount(idx, weights=delta)) / counts
            scale = 1 if key == "length" else 100
            summary = np.mean if key == "length" else np.sum
            comparisons[role][key] = dict(
                auto=round(float(summary(x)), 2), ref=round(float(summary(y)), 2),
                change=round(float(delta.mean() * scale), 2),
                ci=np.round(np.quantile(sims, [.025, .975]) * scale, 2).tolist(),
                auto_only=int((delta > 0).sum()), ref_only=int((delta < 0).sum()))
    return comparisons


def cross_check(items):
    """Check sensitivity to old adjudicated cases only after the blind replay."""
    old = ROOT.parent / "reliable128_20261221_r1" / "逐人指标.csv"
    with old.open(encoding="utf-8-sig") as file:
        previous = list(csv.DictReader(file))
    categories = ("无据过程、错因或速度", "无据能力或状态", "记录错配", "数学错误", "代答")
    stats = {}
    for role, name in (("demo", "旧示范"), ("notes", "旧备课")):
        positives = []
        alerted = []
        for item, label in zip(items, previous, strict=True):
            if item["i"] != int(label["编号"]) or item["qid"] != label["当前题号"]:
                raise ValueError("historical controls do not align")
            if any(int(label[name + "_" + k]) for k in categories):
                positives.append(item["i"])
            if item[role + "_before"] < 1:
                alerted.append(item["i"])
        stats[role] = dict(old_risk=len(positives), also_alerted=len(set(positives) & set(alerted)),
                           missed=sorted(set(positives) - set(alerted)),
                           extra=sorted(set(alerted) - set(positives)))
    return stats

def render(directory, rows, refs, items, decisions):
    def fmt(obj):
        if type(obj) != str:
            obj = json.dumps(obj, ensure_ascii=False, indent=2)
        return escape(obj)
    with (directory / "逐人对照.html").open("x", encoding="utf8") as out:
        out.write("""<!doctype html><html lang=zh><meta charset=utf-8>
        <title>自动修订与逐条修订逐人对照</title><style>
        body{font:16px/1.65 'Microsoft Yahei',sans-serif;color:#173042;max-width:1360px;margin:2rem auto;padding:0 2%}
        pre,td{white-space:pre-wrap;overflow-wrap:anywhere;vertical-align:top;padding:12px}
        pre{font:inherit;background:#eef4f7}table{table-layout:fixed;width:100%;border-collapse:collapse}
        th{background:#195568;color:white;padding:.4rem}td{border:1px solid #cedbe1}
        article{padding:1em 0;border-top:2px solid #add1dc}summary{cursor:pointer;color:#126273}
        small{color:#954120}a{padding:3px;color:#125674}h2{margin:0}
        </style><h1>同一学生的三版材料</h1>
        <p>每人保留原始示范、自动候选和之前逐条修订稿。棕字为匿名模型指出的风险。展开可查历史、自动修订依据和重查。未放行的候选也在内。</p>""")
        for item in items:
            out.write(f'<a href="#p{item["i"]}">{item["i"]}</a> ')
        for row, data, checks in zip(rows, items, decisions, strict=True):
            i = row["i"]
            pair = result("rewrite", i)
            status = "通过逐人检查" if data["pass"] else "待核 " + data["held"]
            out.write(f'<article id="p{i}"><h2>第 {i} 人 · 题 {row["qid"]} · {status}</h2>')
            out.write(f'<pre>{fmt(row["question"])}</pre><details><summary>可引用历史</summary><pre>{fmt(row["history"])}</pre></details>')
            for role, title in SIDE.items():
                out.write(f"<h3>{title}</h3><table><tr><th>原稿</th><th>自动候选</th><th>逐条修订</th></tr><tr>")
                out.write(f"<td>{fmt(row[role])}</td>")
                for arm, text in (("auto", pair[role]), ("ref", refs[i][role])):
                    prefix = f"{arm}_{role}_"
                    labels = [LABELS[k] for k in ("L", "G") if data[prefix + k]]
                    out.write(f"<td>{fmt(text)}<hr>{' · '.join(labels)}<br><small>{fmt(data[prefix+'reason'])}</small></td>")
                out.write("</tr></table>")
            out.write("<details><summary>逐项查看旧稿判定、修改内容、重查和本地报警</summary>")
            for obj in [result("original", i), pair["parts"], result("verify", i), checks]:
                out.write(f"<pre>{fmt(obj)}</pre>")
            out.write("</details></article>")
        out.write("</html>")


def report(directory, summary, items):
    n = len(items)
    lines = ["# 128 人自动修订与逐条修订对照", "",
             f"两路均通过逐人检查的有 {summary['passed']}/{n} 人。整包{summary['decision']}。"
             "每个学生均进入配对盲审，包括自动重查未通过的候选。",
             "", "[逐人原句与核验依据](逐人对照.html) · [逐人指标](pairs.csv) · [统计](summary.json) · [调用复算](account.json) · [验收标准](../预注册.md)",
             "", "## 同题匿名复核", "",
             "每列按全体 128 人计数，最后一行是平均词元数。差值为自动版减逐条版，计数行换算为百分点。95% 区间按 57 道当前题聚类重抽 20,000 次，种子 42。自动在前与逐条在前各 64 人。两版都由同一北邮模型按本轮标准重判。", ""]
    for role, title in SIDE.items():
        lines.extend(["### " + title, "", "|指标|自动|逐条|差值 [95% 区间]|", "|---|---:|---:|---:|"])
        for key, stats in summary["paired"][role].items():
            lo, hi = stats["ci"]
            lines.append(f"|{LABELS[key]}|{stats['auto']:g}|{stats['ref']:g}|{stats['change']:+.1f} [{lo:+.1f}, {hi:+.1f}]|")
        lines.append("")
    if summary["missing"]:
        lines[3:3] = [f"匿名判读未返回完整结果的编号为 {summary['missing']}。两版均按技术未决计入 U 和风险，分母为全体 128 人。其余项目仅统计实际得到的肯定判定。没有给缺失者判定有错或无错。", ""]
    lines.extend(["## 训练前的自动检查", "",
                  "自动程序逐份拆分原稿和候选的断言，用题干与同一名学生的可见历史核对。判为矛盾、无证据或无法判断的断言都计入待核。两轮拆出的断言可能不同，按含问题的人数比较，不能将模型自评当作事实正确率。", "",
                  "|材料|旧稿有待核断言|自动稿有待核断言|本地报警|盲审有风险|盲审缺下一步|原稿平均词元|保留原文字比例|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for role, title in SIDE.items():
        m = summary["screen"][role]
        lines.append(f"|{title}|{m['old']}|{m['new']}|{m['guard']}|{m['blind']}|{m['next']}|{m['old_length']:.1f}|{m['kept']:.1%}|")
    lines.extend(["", "## 断言复核与匿名对照的区别", "",
                  "为控制北邮调用量，修订后重查的 18 人逐人提交，另 110 人按固定顺序分成 55 对，每人有单独的证据编号。双人请求共用上下文，可能相互影响。两组由完成时点决定，不应用来比较提交方法的优劣。最后一步匿名对照始终为每个学生单独提交自己的两版材料。判读模型均为北邮 deepseek-v4-flash。详见[调度变更](../预算与调度变更.md)。", "",
                  "|重查方式|人数|示范有待核断言|备课有待核断言|", "|---|---:|---:|---:|"])
    for mode in ["单人", "双人"]:
        group = [x for x in items if x["mode"] == mode]
        lines.append(f"|{mode}|{len(group)}|{sum(x['demo_after'] < 1 for x in group)}|{sum(x['notes_after'] < 1 for x in group)}|")
    lines.extend(["", "## 同一学生的两路材料", "",
                  "以下仅使用两版共同接受的匿名复核。任一路出现风险或未决即计入。每人只计一次。", "",
                  "|版本|示范或备课有风险|仅示范|仅备课|两路都有|两路均无风险且都有下一步|", "|---|---:|---:|---:|---:|---:|"])
    for arm, label in ARMS.items():
        counts = summary["joint"][arm]
        lines.append(f"|{label}|{counts['union']}|{counts['only_demo']}|{counts['only_notes']}|{counts['both']}|{counts['usable']}|")
    lines.extend(["", "## 限制", "",
                  "本轮用同一模型在分开的请求中生成和复核，匿名顺序不能排除措辞偏好或共同误判。模型拆分有漏项风险，按原文复查具体理由。初审和重查使用题干及旧题时间，未提供当前时刻，不能据此判断相隔多久。题图只保留文字占位，缺图断言单独记录。逐条版有逐题验算和看图复查，自动版仅使用文字材料。提及历史按关键词近似统计。此次只查材料，未测 Qwen 独立首答、参数更新或开发集 Content。", ""])
    lines.extend(["## 初审能否发现旧问题", "",
                  "盲审结束后，另用上轮旧稿的逐条标签复查。旧稿任一历史失实、无据能力、数学错或代答算有风险。初审只要有一个断言报警即算命中该份材料，未必抓到同一句。额外报警可能包括原图才能确认的内容。", ""])
    for role, title in SIDE.items():
        stats = summary["calibration"][role]
        lines.append(f"- {title}上轮有风险的 {stats['old_risk']} 份中，本轮初审报警 {stats['also_alerted']} 份，漏报 {len(stats['missed'])} 份，另有 {len(stats['extra'])} 份在上轮五类问题之外报警。")
    lines.extend(["", "## 不同来源与题型", "",
                  "下表仅展示自动版。最后一行按自动示范正文长度不短于逐条稿筛选，与前四行有重合。", "",
                  "|子组|人数|两路逐人通过|示范有风险|备课有风险|示范有数学联系|示范有下一步|",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for key, name in (("DK", "旧稿来自 DeepSeek"), ("expert", "旧稿为专家回退"),
                      ("text", "纯文字"), ("image", "含图"), ("not_shorter", "示范未缩短")):
        sub = summary["subsets"][key]
        m = sub["metrics"]
        lines.append(f"|{name}|{sub['n']}|{sub['passed']}|{m['auto_demo_risk']}|{m['auto_notes_risk']}|{m['auto_demo_L']}|{m['auto_demo_G']}|")
    lines.extend(["", "## 补查填空题中的倍数关系", "",
                  "第 8 人引出了这项事后检查。程序查找题面“甲是乙的几倍”或“甲是乙的倍”的空缺，再查正文是否把该关系直接填成具体数字。这里只列原句匹配，改写过的等价答案可能漏掉。此项独立于上表的盲审判定和预注册统计。", "",
                  "|版本|材料|匹配人数|其中盲审未标代答的人数|学生编号与命中原句|", "|---|---|---:|---:|---|"])
    for arm, version in ARMS.items():
        for role, name in SIDE.items():
            prefix = f"{arm}_{role}_"
            key = prefix + "filled_relation"
            cases = [d for d in items if d[key]]
            overlooked = sum(not d[prefix + "A"] for d in cases)
            examples = "、".join(f"{d['i']}「{d[key]}」" for d in cases)
            lines.append(f"|{version}|{name}|{len(cases)}|{overlooked}|{examples or '无'}|")
    (directory / "结果.md").write_text("\n".join(lines) + "\n", encoding="utf8")

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--closed-with-missing", action="store_true")
    mode = args.parse_args()
    accounting = audit.check(partial=mode.closed_with_missing)
    if not accounting["complete"]:
        if (accounting["pending"] or accounting["material_replays"] != 128
                or accounting["stages"]["blind"]["end"] is None
                or not accounting["stages"]["blind"]["missing"]):
            raise ValueError("only closed, fully generated comparisons may be reported")
    rows = load_rows()
    refs = blind.load_refs(rows)
    frozen = read(ROOT / "frozen.json")
    results = [evaluate(r, refs[r["i"]], frozen) for r in rows]
    items = [item for item, _ in results]
    pairs = read(ROOT / "groups.json") if (ROOT / "groups.json").exists() else []
    grouped = {i for pair in pairs for i in pair}
    for item in items:
        item["mode"] = "双人" if item["i"] in grouped else "单人"
    checks = [check for _, check in results]
    paired = compare(items)
    passes = sum(d["pass"] for d in items)
    link_ok = all(paired[r]["L"]["auto"] >= paired[r]["L"]["ref"] for r in SIDE)
    decision = "通过" if passes == len(rows) and link_ok else "暂缓训练"
    screen = {}
    joint = {}
    for arm in ARMS:
        demo = {r["i"] for r in items if r[arm + "_demo_risk"]}
        notes = {r["i"] for r in items if r[arm + "_notes_risk"]}
        good = {r["i"] for r in items if r[arm + "_demo_G"] and r[arm + "_notes_G"]}
        joint[arm] = dict(union=len(demo | notes), only_demo=len(demo - notes),
                          only_notes=len(notes - demo), both=len(demo & notes),
                          usable=len(good - demo - notes))
    for role in SIDE:
        screen[role] = dict(
            old=sum(d[role + "_before"] < 1 for d in items),
            new=sum(d[role + "_after"] < 1 for d in items),
            guard=sum(bool(c[role]["flags"]) for c in checks),
            blind=sum(d["auto_" + role + "_risk"] for d in items),
            next=sum(not d["missing"] and not d["auto_" + role + "_G"] for d in items),
            old_length=mean(d[role + "_old_length"] for d in items),
            kept=mean(d[role + "_preserved"] for d in items))
    subsets = {}
    for name, select in [("DK", lambda x: x["source"] == "DK"),
                         ("expert", lambda x: x["source"] == "expert"),
                         ("text", lambda x: not x["image"]),
                         ("image", lambda x: x["image"]),
                         ("not_shorter", lambda x: x["auto_demo_length"] >= x["ref_demo_length"])]:
        group = [x for x in items if select(x)]
        subsets[name] = dict(n=len(group), passed=sum(x["pass"] for x in group),
            metrics={f"{arm}_{role}_{k}": sum(d[f"{arm}_{role}_{k}"] for d in group)
                     for arm in ARMS for role in SIDE for k in ("risk", "G", "L", "M", "P", "A")})
    summary = dict(passed=passes, decision=decision, link_ok=link_ok, screen=screen, calibration=cross_check(items),
                   missing=[x["i"] for x in items if x["missing"]],
                   paired=paired, subsets=subsets, joint=joint, used_event=sum(bool(x["event"]) for x in items))
    directory = ROOT / "analysis01"
    directory.mkdir()
    save(directory / "account.json", accounting)
    save(directory / "summary.json", summary)
    with (directory / "pairs.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    render(directory, rows, refs, items, checks)
    report(directory, summary, items)
    save(directory / "verified.json", {p.name: sha(p) for p in directory.iterdir()})
    print(decision, passes, screen)


if __name__ == "__main__":
    main()
