"""Append only the new paired mathematics review to the checked Word report."""
import sys,json
from pathlib import Path
import word_report as w

def main(wd,expected,conf):
    src=w.src
    assert w.sha(src)==expected and not list(src.parent.glob("~$*学情卡*.docx"))
    cfg=w.load(conf)
    root=w.D
    previous=w.load(root/"word01/published.json")
    assert expected==previous["saved"]
    with (wd/"base.docx").open("xb") as f:f.write(src.read_bytes())
    w.doc=w.Document(wd/"base.docx")
    assert [x.text for x in w.doc.paragraphs if x.style.name=="Heading 1"][-1].startswith("三十一、")
    m=root/cfg["math"];a=root/cfg["reader"];test=root/cfg["tested"]
    data=w.load(m/"verified.json")
    assert w.load(a/"verified.json")["math_review"]==w.sha(m/"verified.json")
    assert w.load(test/"verified.json")["reader"]==w.sha(a/"index.html")
    assert data["table"]==w.sha(m/"paired.csv") and data["calls"]==0
    s=data["stats"]
    matrix=[]
    for key,label in (("v4_public","第一轮"),("v4cycle02e4","第四轮")):
        z=s[key]["all"]
        assert z["n"]==140 and z["E"]+z["H"]-z["both"]==z["either"]
        matrix.append([label,z["E"],z["U"],z["D"],z["H"],z["both"],z["either"]])
    w.page("三十二、第四轮的数学步骤也更好吗？")
    w.text("目前不能下这个结论。第四轮的 Content 最高，但数学和历史仍会出错。后续比较应同时保留原始首答和错误证据。",True)
    w.caption("同一批学生的 140 份首答")
    w.table(["模型","数学错","待核","代答","历史错","两者均有","至少一种"],matrix,[.94,.85,.72,.70,.86,1.15,1.19],range(1,7),10)
    w.text("数学错包括读错题意、错误算式或推理。待核包含条件不明和容易误导的提示。代答包括直接给出候选或部分答案。历史错沿用前页的无据或矛盾标记。末两列只合并数学错与历史错，代答可与其他列重叠。")
    p=data["pairs"]["E"]
    w.text(f"第四轮新标出 {p['wins']} 人有数学问题，另有 {p['losses']} 人不再标出。净差 {p['effect'][0]*100:.1f} 个百分点，按题重采样的 95% 区间为 {p['ci'][0]*100:.1f} 至 {p['ci'][1]*100:.1f}。两轮的待核数也不同。54 人题面只有图像占位符，无法检查原图。")
    w.caption("高分为什么仍要核查")
    w.text("Content 至少 4 分的首答中，第一轮有 6/20 人、第四轮有 7/21 人被标出数学或历史问题。例如第 140 人第四轮得 5 分，写出 320＝x＋(2x＋2)，却引导学生合并左边的 x 项。x 全部在右边。同时，卡中第 770 题记为错误，模型却称答对。")
    w.text("第 3816 题贡献了第四轮 28 分净增中的 12 分。该题 8 人中，第一轮 8 人、第四轮 5 人仍有明确数学问题。若原被减数为 x，减数为 y，则 x−y＝90，10x−y＝3240。两式相减可得 9x＝3150。第 106 人的回复误列 9x＝3240。")
    w.caption("怎样使用这批标注")
    w.text("这是 Codex 知道组别后的本地排查，未标错的回答仍可能有误。未增加裁判调用，未测独立 IC。下一轮只在训练池修正示范，分别验证数学条件、引用的题目和正误。保持训练人数、起点与更新步数一致，检验首答能否兼顾得分和事实。")
    w.links(("按数学和历史筛选",a/"index.html"),("逐人原文与依据",m/"paired.csv"),("配对统计",m/"verified.json"),("评分账本",root/"close01/ledger.csv"))
    assert w.sha(src)==expected
    w.doc.save(wd/"candidate.docx")
    w.write(wd/"export.json",dict(before=expected,candidate=w.sha(wd/"candidate.docx"),input=cfg,script=w.sha(Path(__file__))))
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
