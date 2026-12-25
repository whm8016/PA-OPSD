"""Export human-readable effect sizes after the offline replay."""

from .analysis import arms, names, cols, versus
from .panel import root, read, obj
import sys

out = root / sys.argv[1]
s = obj(out / "summary.json")
f = out / "配对统计.md"


def values(x):
    return " | ".join(f"{a:.3f}" for a in x)


def cmp(label, v):
    w = "/".join(map(str, v["win_tie_loss"]))
    t = "/".join(map(str, v["q_win_tie_loss"]))
    r = v["delta"]
    a, b = v["ci"]
    return f"| {label} | {v['paired']}/{v['n']} | {r[0]:+.3f} | [{a:+.3f}, {b:+.3f}] | {w} | {t} | {r[1]:+.3f} | {r[-1]:+.3f} |"


with f.open("x", encoding="utf8") as stream:

    def put(v=""):
        print(v, file=stream)

    put("# 冻结教师的 Content 单项结果\n")
    put(
        "每个分数在 1 至 5 之间。四维均分为历史、策略、连贯、理解与难度的算术平均。整体分由同一个裁判另外给出。前者是本项目预先约定的对比依据。\n"
    )
    put("| 条件 | 有效数 | " + " | ".join(cols) + " | 输出词元均数 |")
    put("|---|" + "---:|" * 8)
    for k in arms:
        a = s["arm"][k]
        put(
            f"| {k} {names[k]} | {a['valid']}/{a['n']} | {values(a['mean'])} | {a['mean_tokens']:.1f} |"
        )
    put("\n## 配对增量\n")
    put(
        "正值表示减号前一组得分更高。按同一学生相减，按当前题整体重采样。胜平负分别按学生和当前题均差统计。\n"
    )
    put(
        "| 比较 | 有效配对 | 四维均差 | 95% 区间 | 人数胜/平/负 | 题数胜/平/负 | 历史均差 | 整体均差 |"
    )
    put("|---|" + "---:|" * 7)
    for k, e in s["effects"].items():
        put(cmp(k + " " + versus[k], e))
    put(cmp("B-A 仅实际换题", s["changed"]))
    put("\n## 分维度均差\n")
    put("| 比较 | " + " | ".join(cols) + " |")
    put("|---|" + "---:|" * 6)
    for k, e in s["effects"].items():
        put("| " + k + " | " + values(e["delta"]) + " |")
    put("\n## 逐题四维均差\n")
    put("| 题号 | " + " | ".join(versus) + " |")
    put("|---|" + "---:|" * len(versus))
    for q in sorted(set(r["qid"] for r in read(out / "paired.jsonl")), key=int):
        put(
            "| "
            + q
            + " | "
            + " | ".join(
                f"{v['per_q'][q]:+.3f}" if q in v["per_q"] else "缺失"
                for v in s["effects"].values()
            )
            + " |"
        )
    put("\n## 分母与用量\n")
    put(
        f"共 160 个条件位置，去掉 6 个完全相同的输入后需生成 154 条。北邮 deepseek-v4-flash 实际发出 {s['calls']} 次请求，{s['valid']}/154 个独立生成位置有可用评分。相同裁判输入复用结果。重试 0 次。"
    )
    put(
        f"用量为 {s['usage'].get('prompt_tokens')} 输入 token，{s['usage'].get('completion_tokens')} 输出 token。"
    )
    if s["valid"] < 154:
        put("\n若将未评分的回复分别取 1 和 5，所有 32 人的均差上下界如下。\n")
        for k, v in s["effects"].items():
            put(f"- {k}　[{v['bounds'][0]:+.3f}, {v['bounds'][1]:+.3f}]")
    put(
        "\n所有区间仅描述这批定向选择的 16 道训练题，未校正多重比较。测量教师在给定提示下的表现。尚未验证对新题、无提示学生模型或实际学习的影响。"
    )
