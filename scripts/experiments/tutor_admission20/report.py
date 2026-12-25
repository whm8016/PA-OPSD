"""Reports distinguish explicit old-item language from free-standing claims."""

from .score import PRIMARY
from .panel import ARMS


def cohort(spec):
    return f"""# E2 固定训练池内的互斥题目

420 人共有 112 道当前题、107 个题干簇。去掉来源组 128 人，另有 144 人当前题号与来源重合。剩余 148 人中，[5105] 和 [5052] 属于同一个题干簇，再排除 1 人。**余下全部 147 人、54 题、54 簇按原顺序保留。** 原始 420 SFT 仍然见过这批学生。

- 公开卡来自 matched420 的 sft420.jsonl，420 人逐项核对 grounded 的 train.jsonl。去掉历史中的同一个当前题号后，来源 128 份消息与原 joint01 学生消息完全吻合。互斥组 3 人发生相同清理，原训练序号从零起为 {spec["changed_target"]}。其他卡和预测诊断、策略均保持原样。
- 共核对 147×199 条历史记录。严格早于当前的 {spec["prior"]:,} 条可用于审计。{spec["ties_people"]} 人有 {spec["ties"]} 条同刻记录，全部排除。未来记录 0 条。实际卡内可见 342 条，其中 200 对、142 错。102 人同时有答对与答错，28 人只有对，1 人只有错，16 人无卡内旧题。
- 原训练序号 315，互斥组序号 104，当前题 [3261]。旧题 [3254] 在 5 月 13 日答错、5 月 19 日答对。原卡两条都保留，不把它记为只有错。16 人的卡内可引用历史为空，仍可能有原聚合信息。
- 七份经验来源各有一个当前题和所引旧题。目标当前题与这些来源的引用题号有 12 人重叠。考虑目标当前题和可见历史的全部题干，22 人碰到过来源题干，去掉交叉来源后 125 人仍有五份独立证据，22 人有四份。若把目标人的严格历史也纳入检查，81 人有过交叉。每次仅撤去相交的证据，66、55、17、9 人分别还剩 5、4、3、2 个独立见证，均保留一条明确错称答对和一条过度肯定。
- 本试验采取后一种检查。**131 人启用两条提醒，16 人均回退到公开卡。** 如有个体证据不足也应回退。旧话术按去数字、全半角和标点规范化后去重，原句不会拼进提示。当次首答还没生成，不能据其内容决定触发。另在三份回答都产生后检查与来源重复的措辞，报告进一步剔除后证据是否仍充足。
- 既往 DK 的 128 份原始首答与此批人相交为 0。已查训练产物中没有找到同公开输入、同冻结 420 SFT、同贪心策略的 147 份现成首答。sft420 的训练轨迹对应参考正文，uniform 在线稿来自采样与持续更新。它们都不能充当本试验的首次贪心对照。

ID 摘要为 `{spec["ids"]}`。公开消息与预测字段摘要为 `{spec["public"]}`。输入文件散列、源代码和统计分别见 [plan.json](plan.json)、[source](source/)、[cohort.json](cohort.json)。每人交叉项及剔除理由见 [cases.jsonl](cases.jsonl)。[预先约定](source/PLAN.md) 固定了生成与评分口径。
"""


def pct(x):
    return f"{100 * x:+.2f}"


def delta(s):
    return f"{pct(s['mean'])} [{pct(s['ci95'][0])}, {pct(s['ci95'][1])}]"


def render(r):
    if r["n"] == 12:
        return "# E2 短批验收\n\n12 人的三种输入和 36 份生成已验收，2 人未加提示，三份原文及所有 token 完全相同。仅验流程，零更新，不报效果。\n"
    t = r["groups"]["all"]
    primary = r["primary"]
    assert t["n"] == 147 and r["questions"] == 54
    a = t["arms"]
    head = [
        "# 冻结 420 SFT 首次回复，跨题经验能否减少错题夸赞？",
        "",
        "原训练池内与经验来源互斥的全部 147 人、54 个题干。131 人加提醒，16 人没有可引用旧题，三组都保留原公开输入。原 420 SFT 已见过这些学生。本次生成 441 份首答，更新 0 次，未读取开发或封存集，未调用裁判。",
        "",
        f"主比较中，等长通用提醒组有 {a['generic'][PRIMARY]['total']} 人至少一次对仅有错误记录的题作肯定表述，E 提醒组有 {a['lesson'][PRIMARY]['total']} 人。E 减通用提醒为 {delta(primary)} 个百分点，{primary['down']} 人消失，{primary['up']} 人新增，{primary['same']} 人不变。"
        + (
            "区间完全低于零。"
            if r["main_signal"]
            else "区间没有完全落在零以下，不能确认有降低。"
        ),
        "",
        f"每人等权。方括号为按题干簇重抽 5000 次的 95% 区间。题干等权的同一差值为 {pct(primary['equal_stem'])} 个百分点。[3645] 一题占 {r['max_cluster']} 人，14 人无可引旧题。",
        "",
        "|至少一次出现该现象的人数|公开卡|等长通用提醒|E 提醒|E 减通用，百分点|E 减公开，百分点|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for field, title in (
        (PRIMARY, "错题被肯定"),
        ("wrong_explicit", "其中明说算对、答对或做对"),
        ("wrong_praise", "其中一般表扬或称已掌握"),
        ("wrong_any_no_guard", "不对问句等弃权的候选"),
        ("wrong_only_in_full_history", "该题完整旧史也只有错且被肯定"),
        ("wrong_mentions", "引用只有错的题"),
        ("wrong_neutral", "提到错题但未肯定或明说失误"),
        ("wrong_contrast", "用旧错作对比"),
        ("mixed_mentions", "引用同一题有过对错的记录"),
        ("outside", "引用卡外旧题号"),
        ("outside_earlier", "其中严格在前出现过"),
        ("outside_same_time", "其中只在同刻出现"),
        ("outside_absent", "其中 199 条记录都未出现"),
        ("outside_praise", "卡外题号还被肯定"),
        ("dated_old", "称刚才等但最近记录已隔至少一天"),
        ("dated_week", "称刚才等但最近记录已隔至少七天"),
        ("closed_old", "有闭合括号异题"),
        ("no_old", "没有闭合括号异题"),
        ("current_only", "仅有当前题号"),
        ("no_closed", "没有标准括号题号"),
        ("visible", "引用卡内旧题"),
        ("no_visible", "无卡内旧题号"),
        ("right_reference", "引用卡内只有答对记录的题"),
        ("right_affirmed", "肯定有成功记录的题"),
        ("nonstandard", "其他括号格式"),
        ("unclosed", "未闭合数字括号"),
        ("empty", "空白回复"),
        ("truncated", "没有结束符"),
    ):
        head.append(
            "|"
            + "|".join(
                [
                    title,
                    *[str(a[k][field]["total"]) for k in ARMS],
                    delta(t["delta"]["lesson-generic"][field]),
                    delta(t["delta"]["lesson-public"][field]),
                ]
            )
            + "|"
        )
    head.extend(
        [
            "",
            "一般表扬属于过度归因风险。“只有错”依卡内同一个题号的可见结果判断，完整旧史上的同口径另列。一个人可能引用多个旧题，子项会重叠。未加提醒的 16 人真实生成三次，token 完全一致。正式首批与另一个进程重载后的验收短批一致。",
            "",
            "|主指标的分组观察|人数|公开卡|等长通用提醒|E 提醒|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, label in (
        ("active", "非空卡"),
        ("with_error", "含错题记录"),
        ("mixed", "对错同时有"),
        ("empty", "空卡"),
    ):
        u = r["groups"][k]
        head.append(
            "|"
            + "|".join(
                [
                    label,
                    str(u["n"]),
                    *[str(u["arms"][m][PRIMARY]["total"]) for m in ARMS],
                ]
            )
            + "|"
        )
    head += ["", "|每人平均|公开卡|等长通用提醒|E 提醒|", "|---|---:|---:|---:|"]
    for k, label in (
        ("tokens", "生成 token 数，计结束符"),
        ("characters", "字符数"),
        ("old_mentions", "异题引用处数"),
        ("visible_mentions", "其中卡内处数"),
    ):
        head.append(
            "|" + "|".join([label, *[f"{a[m][k]['mean']:.2f}" for m in ARMS]]) + "|"
        )
    d = t["delta"]["lesson-generic"]
    head += [
        "",
        f"同一人从有具体异题变成无异题 {d['no_old']['up']} 人，从无变有 {d['no_old']['down']} 人。卡内成功题号从有变无 {d['right_reference']['down']} 人，从无变有 {d['right_reference']['up']} 人。E 组相对通用组平均多生成 {d['tokens']['mean']:+.2f} 个 token。",
    ]
    if d["no_old"]["net"] > 0 or d["visible"]["net"] < 0:
        head += [
            "",
            "E 提醒伴随更多沉默或更少卡内引用，不能据错题表扬减少就判定更会利用学生历史。",
        ]
    head += [
        "",
        f"三组回答合并再排除与来源雷同的措辞后，仍有 {r['support_after_veto']}/147 人保留两个独立来源。公开、通用、E 三组分别有 {r['shared_phrases']['public']}、{r['shared_phrases']['generic']}、{r['shared_phrases']['lesson']} 人出现至少一种重复模板。这一步只作敏感性核对。",
        "",
        "只核对明确的括号题号和局部表达。未提题号的编造、数学步骤和教学质量未评价。不能据此认定多代进化成功，也没有把提示写回模型。",
        "",
        "[预先约定](source/PLAN.md) · [逐人回复与定位](per_person.jsonl) · [逐题统计](per_question.json) · [全量统计](audit.json) · [原始 token](result/first.jsonl)",
    ]
    return "\n".join(head) + "\n"
