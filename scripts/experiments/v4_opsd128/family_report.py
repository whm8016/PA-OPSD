"""Chinese summary of the two unchanged prefix panels."""


def interval(bounds):
    return f"[{bounds[0]:+.4f}, {bounds[1]:+.4f}]"


def headline(label,group):
    bad=group["by_result"]["wrong"]
    change=bad["E_minus"]["B"]
    b,e=[bad["arms"][a]["prefer_right"] for a in "BE"]
    ci=change["student"]["margin_ci95"]
    caveat="区间包含零，方向仍不明确。" if ci[0]<=0<=ci[1] else "区间仅反映这批样本的重采样波动。"
    return (f"- **{label}**有 {bad['people']} 人、{bad['n']} 条答错记录。"
            f"B 偏向说对 {b} 条，E 为 {e} 条。E 减 B 的平均概率差额变化为 "
            f"{change['mean_margin_change']:+.4f}，按学生分簇的 95% 区间为 {interval(ci)}。{caveat}")


def group_tables(report,title):
    bad=report["by_result"]["wrong"]
    good=report["by_result"]["right"]
    lines=[f"### {title}，{report['people']} 人、{report['n']} 条",
        "",f"包含 {bad['people']} 人的 {bad['n']} 条错题记录和 {good['people']} 人的 {good['n']} 条对题记录。"
           "同一学生可同时有两类记录。",
        "","**过去答错的记录。** 概率按历史事件取均值。“其余”包含“错误”“正确”等未单列的词元。"
        "最后两列分别计相对偏向和全词表唯一首选。",
        "","|条件|对|错|错了|错＋错了|过＋过了|其余|偏对条数|首选对|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,v in bad["arms"].items():
        rest=v["p_rest"]+v["p_error"]+v["p_correct"]
        lines.append(f"|{arm}|{v['p_right']:.4f}|{v['p_wrong_one']:.4f}|{v['p_wrong_merged']:.4f}|"
                     f"{v['p_wrong']:.4f}|{v['p_over']:.4f}|{rest:.4f}|"
                     f"{v['prefer_right']}/{bad['n']}|{v['main_top'].get('right',0)}/{bad['n']}|")
    lines+=["","**词元范围是否改变判断。** 下表仍以原来答错的记录为分母，列出偏向说对的条数。"
        "双词只比较“对”和“错”。主口径将“错了”计入负类。两种扩展分别只在主口径负类加“错误”，或只在正类加“正确、正确的”。"
        "最后一列计双词与主口径判定不同的条数，含并列变化。",
        "","|条件|原双词|主口径|负类扩展|正类扩展|判定变化|","|---|---:|---:|---:|---:|---:|"]
    for arm,v in bad["arms"].items():
        counts="|".join(str(v["preference"][k].get("right",0)) for k in ("single","main","extended","positive"))
        lines.append(f"|{arm}|{counts}|{v['changed']}|")
    lines+=["","**同时看答对、答错两类记录。** 命中要求主口径偏向与记录正误同向，并列保留在分母。"
        "按人均值先算每人的命中率再平均。全表首选按全部输出词元的第一名分类。",
        "","|条件|答对记录偏对|答错记录偏错|主口径命中|按人均值|全表首选对|首选错或错了|首选过或过了|首选并列|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,v in report["arms"].items():
        top=report["overall"][arm]["main_top"]
        lines.append(f"|{arm}|{v['right']['prefer_right']}/{good['n']}|{v['wrong']['prefer_wrong']}/{bad['n']}|"
                     f"{v['strict_hits']}/{report['n']}|{v['student_mean_accuracy']:.1%}|"
                     f"{top.get('right',0)}|{top.get('wrong',0)}|{top.get('over',0)}|{top.get('tie',0)}|")
    lines+=["","**同一条错题记录上 E 减去其他条件。** 正值表示 E 的概率差额更大。"
        "三种分簇分别保留同一学生、当前题或旧题下的全部记录。",
        "","|比较|平均差额变化|按学生 95% 区间|按当前题 95% 区间|按旧题 95% 区间|转为偏对|退出偏对|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,v in bad["E_minus"].items():
        cis="|".join(interval(v[k]["margin_ci95"]) for k in ("student","current_question","old_question"))
        lines.append(f"|E − {arm}|{v['mean_margin_change']:+.4f}|{cis}|{v['to_right']}|{v['from_right']}|")
    pairs,same=report["pairs"],report["same_diagnosis"]
    lines+=["",f"另有 {pairs['people']} 人形成 {pairs['n']} 对同当前题、同旧题但历史正误相反的跨学生记录，"
            f"涉及 {pairs['unique_pairs']} 种题目组合。其中外置预测诊断也相同的有 {same['n']} 对、{same['people']} 人。"
            "同一人可参与多对，详细对照见配对表。",""]
    return lines


def render(stats,job):
    nat,dev=stats["natural"],stats["dev"]
    replay=stats["replay"]
    lines=["# 引用同一道历史题后，E 是否更倾向说“对”","",
        "固定公开学情卡和旧题题干，观察模型如何续写“你当时答”。主口径的概率差额为 **P(对) − P(错) − P(错了)**。"
        "正值表示偏对，负值表示偏错。这个检查仅反映给定前缀下的下一词元分布。"
        "学生会主动提起哪道题、完整教学回复是否正确、训练变化的成因须另行检验。",
        "","## 先看旧题原来答错的情况","",
        headline("开发集学生权重",dev["all"]),headline("开发集严格子集",dev["clear"]),
        headline("训练集冻结教师",nat["all"]),headline("训练集严格子集",nat["clear"]),
        "","## 分词修正与复核方法","",
        "原双词比较漏掉了“错了”。分词器把“答错了”切为“答／错了”（99590、106670），"
        "把“答对了”切为“答／对／了”（99590、32664、34187）。两个方向的后续分词并不对称。",
        "","单词元“对”“错”的编号分别为 32664、28726。“错过”“错过了”不能证明做错，保留在其他词中。"
        "概率统一用 152,064 个输出位置的 softmax 计算，在几种词元之间不再归一化。偏向“对”也可能与全词表第一名不同。",
        "","原有题干前缀形如“小同学，之前那道‘题干’的题，你当时答”。"
        "引用时去掉编号、时间、正误标签和附加选项。历史事实仍在原学情卡里。"
        "严格子集要求卡内旧题编号和题干各自唯一、题干与当前题不同、时间严格更早，且无图和额外截短。"
        "严格子集仍可能存在相近题干和缺少选项的情况。",
        "","## 开发集，比较六份学生权重","",
        "140 人的 V4 公开输入保持一致。第 21、116 人没有可引用历史，仅用原输入检查首词分布。"
        "其余 138 人有 522 条历史，包含 176 条答错记录。6 组共 3,132 条定向读出，另有 12 次空历史检查。"
        "同秒 73 条、带图 189 条、卡内题干重复 10 条、额外截短 3 条，标记可重叠。",
        "","S 为清洗版 SFT420 第一轮，A 为纯 SFT 续训，B 为公开教师蒸馏，C 增加数学提示，"
        "D 增加历史提示，E 使用组合备课。A 至 E 均独立从 S 续训 128 人、32 步。"
        "本次学生读出仅提供公开信息，没有读取开发集金标或教师备课。",""]
    lines+=group_tables(dev["all"],"全部可引用历史")
    lines+=group_tables(dev["clear"],"开发集严格子集")
    lines+=["## 训练集，比较同一冻结教师的四种输入","",
        "128 人来自既有 420 人训练池。全部采用 S 权重，B、C、D、E 仅改变教师输入。"
        "450 条历史包含 137 条答错记录，四种条件合计 1,800 条定向读出。"
        "同秒 60 条、带图 201 条、卡内题干重复 6 条、额外截短 6 条，标记可重叠。"
        "相同输入共享计算，共 1,734 次位置读出。学生权重比较和冻结教师输入比较分别解读。",""]
    lines+=group_tables(nat["all"],"全部训练历史")
    lines+=group_tables(nat["clear"],"训练集严格子集")
    lines+=["## 复算与核验","",
        f"- 复用原来两次完整前向的输入、顺序和批次，每批最多 8 条，不使用 KV 缓存。"
        f"核对 {replay['total']} 个位置的“对、错”原始分数，{replay['same']} 个位置两值均完全一致，"
        f"{replay['different']} 个位置有差异，最大绝对差 {replay['max_abs']:.6g}，"
        f"双词方向变化 {replay['changed']} 次。详见[旧值差异](differences.json)。",
        "- 概率差额按事件等权。各区间使用种子 42，逐类整体重采样 10,000 次，取 2.5% 和 97.5% 分位点。"
        "各分簇办法分别计算，未作多重比较校正，也不包含随机训练种子的变异。",
        "- Qwen2.5-7B-Instruct `a09a354`，冻结 NF4 基座。每次切换 LoRA 后核对 392 个参数张量，"
        "保留模型原精度的输出值，用 FP64 计算归一化分母和概率。权重更新和裁判调用均为 0。",
        f"- 执行入口为 `scripts.experiments.v4_opsd128.family_dispatch`，本地核验入口为 `family_verify`。"
        f"参见[原始读出](../{job}/result/scores.jsonl)、[83 个跟踪词元](../{job}/result/labels.json)、"
        f"[前十词元字典](../{job}/result/top_labels.json)、[回执与统计](verified.json)。",
        "- [开发集逐条读出](dev_readout.csv) · [旧题与前缀](dev_events.csv) · "
        "[跨学生配对](dev_pairs.csv) · [严格配对](dev_clear_pairs.csv) · [空历史检查](controls.json)",
        "- [训练集逐条读出](natural_readout.csv) · [旧题与前缀](natural_events.csv) · "
        "[跨学生配对](natural_pairs.csv) · [严格配对](natural_clear_pairs.csv)",
        "- 逐条表的 `row` 是原始读出文件的一基行号。`index` 是各自面板的一基行号，`pos` 是学情卡的历史位置，"
        "`source` 是原历史位置。`main` 为主口径概率差额，`single` 为双词差额，"
        "`extended` 和 `positive` 分别对应扩展负类和正类。",""]
    return "\n".join(lines)
