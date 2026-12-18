"""Audit completed stages and build the complete diagnosis table and run index."""
from pathlib import Path

from . import BASE
from .common import checked, data, dump

ENDPOINT = {
    "original":"原统计＋题干", "A":"严格在先异题", "B":"A＋题目结构",
    "C":"B＋状态计数", "D":"C＋平滑与时间", "E":"D 的同题错配",
    "released":"既有发布组", "writer":"既有写作路由",
}
BOUNDARY = {
    "original":"原统计＋题干", "earlier":"只去同时刻", "other":"只去同题", "strict":"严格在先异题",
    "original_B":"原统计＋题目结构", "original_C":"原统计＋结构与状态计数",
    "original_D":"原统计＋结构、计数、平滑与时间",
    "original_window":"原统计＋整体和近期状态", "strict_window":"严格在先异题＋整体和近期状态",
}
LABELS = {"Conceptual Gap":"概念", "Procedural Error":"步骤", "Recall Failure":"回忆", "Transfer Deficit":"迁移"}


def table(folder, names):
    source = checked(folder, "results.json")
    all_results = data.read_json(source)
    doc = [f"## [{folder}](../{folder}/results.json)", ""]
    for title, split in all_results.items():
        n = split["n"]
        doc.extend([f"### {title} · {n} 人 · {split.get('questions', '')} 道当前题".replace("·  道当前题", ""), "",
            "| 组别 | 正确 / 全部 | Macro-F1 | 概念召回 | 步骤召回 | 回忆召回 | 迁移召回 |",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for name,s in split["scores"].items():
            assert s["total"] == n and sum(k["support"] for k in s["classes"].values()) == n
            per = [f"{s['classes'][q]['correct']}/{s['classes'][q]['support']}" for q in LABELS]
            doc.append("| "+" | ".join([names[name], f"{s['correct']}/{n}", f"{s['macro_f1']:.5f}", *per])+" |")
        doc.extend(["", "<details>", "<summary>展开各组混淆矩阵</summary>", "",
                    "行是真实标签，列是预测标签。最后一列保留未输出或无效标签。", ""])
        for name,s in split["scores"].items():
            if "matrix" in s:
                assert list(LABELS) == split["labels"][:4]
                values = s["matrix"]
            else:
                values = [[s["confusion"][q][v] for v in (*LABELS,"missing")] for q in LABELS]
            assert sum(sum(r) for r in values)==n and sum(r[j] for j,r in enumerate(values))==s["correct"]
            doc.extend([f"**{names[name]}**", "", "| 实际标签 | 概念 | 步骤 | 回忆 | 迁移 | 无效 |",
                        "|---|---:|---:|---:|---:|---:|"])
            for label,row in zip(LABELS.values(),values,strict=True):
                doc.append("| "+" | ".join([label,*map(str,row)])+" |")
            doc.append("")
        doc.extend(["</details>",""])
    return doc


def run(out, endpoint, boundary):
    d = ["# 诊断单项离线复核", "",
         "固定 420/140/140 划分。oof 为训练池按题留出的预测，stage 为第二阶段样本，dev 为开发集。对四个标准类别保留全部分母。无语义裁判，未启用封存集。", ""]
    d += table(endpoint, ENDPOINT)
    d += table(boundary, BOUNDARY)
    (out/"诊断单项.md").write_text("\n".join(d),encoding="utf8")
    doc = ["# 运行目录索引", "", "路径均相对于本次运行根目录。复跑时保持依赖目录名，给当前运行另取唯一名称。已存输出均按运行回执核验。", "",
        "| 运行 | 状态 | 入口与参数 | 文件散列数 |", "|---|---|---|---:|"]
    refs = {}
    for folder in sorted(BASE.iterdir()):
        if folder==out or not folder.is_dir():
            continue
        if not (folder/"config.json").exists():
            assert folder.name=="autodl01"
            continue
        c = data.read_json(folder/"config.json")
        s = data.read_json(folder/"status.json")
        assert s["status"] in ("done","failed")
        assert c["api"]==0 and c["plan"]==data.digest(BASE/"预案.md")
        n = 0
        for field,path in (("files",folder),("code",folder/"code")):
            for f,h in (s if field=="files" else c)[field].items():
                assert data.digest(path/f)==h, (folder,f)
                n += 1
        refs[folder.name] = {"status":s["status"], "checked":n, "config":data.digest(folder/"config.json")}
        doc.append(f"| [{folder.name}](../{folder.name}/config.json) | [{s['status']}](../{folder.name}/run.log) | "
                   f"`{c['stage']} {folder.name} {' '.join(c['args'])}` | {n} |")
    doc += ["", "GPU 源输出及配置见 [AutoDL 回传核验](../autodl01/回传核验.md)。本次索引只对本机归档。", ""]
    (out/"运行索引.md").write_text("\n".join(doc),encoding="utf8")
    dump(out/"receipt.json",refs)
    print("verified",len(refs),sum(x["checked"] for x in refs.values()))
