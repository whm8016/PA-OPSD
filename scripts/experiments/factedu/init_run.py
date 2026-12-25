"""Freeze experimental protocol before obtaining model reviews."""
from .batch import ROOT, CAP, sha, save
from .evidence import build

PROTOCOL = """# 固定 128 人自动修订与逐条修订的配对实验

旧包每人两份材料，各按原文做基于证据的断言核查，最多一轮自动修订，再独立重查。自动程序不能使用旧修订稿、已标的问题、题号补丁、图形手工转写或逐题改写。只读文字及可见选项，图中事实不能猜。旧题正误由日志约束。保留原文、证据、改动及每次原始回答。盲审前冻结自动候选，生成阶段与对照隔离。技术失败可重试，不能根据评分重抽候选。

旧稿、自动候选和逐条稿分别报告。自动候选对逐条稿作随机换序同题匿名评审，未通过重查的自动稿也送审，不能用逐条稿替换或删人。每人每路记录无据过程、能力、历史错配、数学错、泄答、未决、有效数学联系、有效下一步。记录提历史和长度，按当前题聚类估计配对差异。模型判读可能误报和漏报，检查具体原句。与旧人工逐条审阅的历史数字分开。未决、缺稿不算通过。

严格准入适用于整包。每人两路复核均须达到全部断言有据且合规（原来满分允许持平），本地安全检查无报警，盲审无前六类问题并有有效下一步。示范加 EOS 不超过训练上限 320 个词元。两路有效联系人数分别不低于同一盲审的逐条版。有一人未通过则不发训练包，不启动后续训练。没有人工调分、删人、改包或指定题号放行。实验判定针对这一批材料，不能推断独立首答效果。

北邮 DeepSeek V4 Flash，温度 0。四阶段各 128 次，含重试最多 544 次。此上限与之前逐条修订的 456 次相加不超过 1000。此实验不调用开发集裁判。"""

if __name__ == "__main__":
    rows = build()
    ROOT.mkdir(parents=True)
    (ROOT / "预注册.md").write_text(PROTOCOL, encoding="utf8")
    save(ROOT / "rows.json", rows)
    save(ROOT / "inputs.json", dict(sha=sha(ROOT / "rows.json"), n=len(rows),
         protocol=sha(ROOT / "预注册.md"), cap=CAP, q=len({r["qid"] for r in rows})))
    print(ROOT, len(rows))
