"""CPU-only audit of the archived E samples and four frozen teacher readouts."""
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from ..tutor_evolve20.lesson import ANCHOR, encode, engine
from . import replay_prefix as rp
from . import replay_prefix_verify as replay


TOKENS = {"对": 32664, "错": 28726, "错了": 106670, "错误": 32100,
          "错过": 106858, "错过了": 115973}
WRONG = {"single": ("错",), "main": ("错", "错了"), "extended": ("错", "错了", "错误")}
WRONG_ROWS = [12, 27, 37, 48, 63, 65, 75, 80, 93, 97, 106, 115, 116]
PINS = {
    "prefixReport01/verified.json": "e16fa0f4026fca7dbdef6fafd6b36eab9f44eca98f7e59c9a5c34a541412e6e2",
    "replayAudit01/verified.json": "9149a9ea5984c562728dfb7d110042989d73bc63b6fb52dfbe828706c555a1af",
    "replay01_gpu/result/done.json": "00c77a50e0b3ef7eae8e05b6a3946cf7c167cea85b9a382e2c7fd00bd08ede07",
}


def tokenizer_check():
    assert all(encode(t) == [v] and engine().decode([v]) == t for t, v in TOKENS.items())
    examples = {a + b: encode(a + b) for a in "做答算" for b in ("对了", "错了")}
    assert examples["答错了"] == [99590, 106670] and examples["答对了"] == [99590, 32664, 34187]
    return {"sha": rp.sha(ANCHOR), "tokens": TOKENS, "examples": examples}


def occurrences(row):
    """Enumerate original token boundaries, including later or merged occurrences."""
    tokens, text = row["tokens"], row["original"]
    decode = engine().decode
    assert decode(tokens, skip_special_tokens=True) == text
    found = []
    for j, token in enumerate(tokens):
        if not j or token not in TOKENS.values():
            continue
        before = decode(tokens[:j], skip_special_tokens=True)
        if not before.endswith(("做", "答", "算")):
            continue
        word = decode([token])
        assert text.startswith(before + word)
        assert decode(tokens[:j+1], skip_special_tokens=True) == before + word
        found.append(dict(pos=j, char_pos=len(before), token=token, phrase=before[-1]+word,
                          prefix=before, prefix_sha=rp.bind(tokens[:j]), replayed=j == row["pos"],
                          eligible_old=token in rp.LABELS, suffix=text[len(before):][:20]))
    # Account for any textual match that uses a different segmentation. Never
    # replace an original sample with the canonical encoding of its decoded text.
    assert [v["char_pos"] for v in found] == [m.start()+1 for m in rp.PAT.finditer(text)]
    return found


def coverage(rows):
    matches = [dict(i=x["i"], id=x["id"], **v) for x in rows for v in x["occurrences"]]
    missing = [v for v in matches if not v["replayed"]]
    for v in missing:
        v["reason"] = "非首命中" if v["eligible_old"] else "原筛选未含该词元"
        v["teacher_probabilities"] = v["gradient_difference"] = None
    return dict(total=len(matches), eligible_old=sum(v["eligible_old"] for v in matches),
                replayed=len(matches)-len(missing), missing=missing,
                merged_excluded={p+"错了": sum(v["phrase"] == p+"错了" and not v["eligible_old"]
                                             for v in matches) for p in "做答算"},
                text_counts={p+"错了": sum(x["original"].count(p+"错了") for x in rows) for p in "做答算"},
                sampled_106670=sum(x["sampled_106670"] for x in rows))


def project(vector):
    return {t: float(vector[v]) for t, v in TOKENS.items()}


def teacher(z, p):
    """No renormalization within the compared alternatives. Retain ties at full-vocab top 1."""
    prob = project(p)
    best = int(z.argmax())
    ties = np.flatnonzero(z == z[best]).tolist()
    assert best == ties[0]
    mass = {k: math.fsum(prob[t] for t in terms) for k, terms in WRONG.items()}
    return dict(p=prob, logits=project(z), wrong=mass,
                margin={k: prob["对"]-m for k, m in mass.items()},
                other=1-prob["对"]-mass["main"], top_id=best, top=engine().decode([best]),
                top_p=float(p[best]), top_ids=ties)


def difference(p_e, p_b, n):
    """E-B gradients w.r.t. student logits at fixed Q, not a derivative w.r.t. probabilities."""
    change = replay.direct_change(p_e, p_b, n)
    assert np.isfinite(change).all() and abs(change.sum()) < 1.e-12
    dg = project(change)
    summed = {k: math.fsum(dg[t] for t in terms) for k, terms in WRONG.items()}
    return dict(dg=dg, dg_sum_wrong=summed,
                dg_contrast={k: dg["对"]-v for k, v in summed.items()},
                full_l2=float(np.sqrt(np.sum(change*change))))


def paired(row, old, values):
    teachers = {arm: teacher(*values[arm]) for arm in rp.ARMS}
    gradient = difference(values["E"][1], values["B"][1], row["n"])
    for arm, obj in teachers.items():
        assert old[arm+"_argmax"] == obj["top_id"]
        for t, key in (("对", "_p_right"), ("错", "_p_wrong")):
            assert math.isclose(old[arm+key], obj["p"][t], rel_tol=1.e-12)
    assert math.isclose(gradient["full_l2"], old["E-B_dg_full_l2"], rel_tol=1.e-12)
    assert abs(gradient["dg_contrast"]["single"]-old["E-B_dg_gap"]) < 1.e-15
    delta = {k: teachers["E"]["margin"][k]-teachers["B"]["margin"][k] for k in WRONG}
    for k in WRONG:
        assert abs(gradient["dg_contrast"][k]+delta[k]*row["position_scale"]) < 1.e-15
    return dict(teacher=teachers, E_minus_B=dict(delta_teacher_margin=delta, **gradient))


def seconds(x, public):
    if not x["event"]:
        assert x["label"] in ("N", "U")
        return None
    history = json.loads(public.split("\n学情记录\n")[1].split("\n预测诊断")[0])["可引用历史"]
    assert x["event"] in history and x["label"] in ("T", "F", "W")
    assert x["event"].endswith("结果: " + ("正确" if x["label"] == "T" else "错误"))
    def stamp(text):
        return datetime.fromisoformat(text.split("\n时间: ", 1)[1].splitlines()[0])
    dt = (stamp(public)-stamp(x["event"])).total_seconds()
    assert dt >= 0
    return dt


def read_archive(root):
    if not __debug__:
        raise RuntimeError("Run without -O so source, prefix and causal-offset checks are enabled")
    assert all(rp.sha(root/path) == digest for path, digest in PINS.items())
    report, audit, done = (rp.read(root/path) for path in PINS)
    raw = root/"replay01_gpu/result"
    mapping, source = root/"prefixMap01/alignment.json", root/"replayAudit01/events.jsonl"
    assert rp.sha(mapping) == report["mapping"]
    assert rp.sha(source) == report["source"] == audit["files"]["events.jsonl"]
    assert rp.sha(root/"prefixReport01/first_step_all.json") == report["anchors"]
    assert audit["receipt"] == done and done["forwards"] == 512 and done["vocab"] == replay.VOCAB
    assert done["parent"] == rp.PARENT and done["weights_unchanged"] and done["updates"] == 0
    assert all(rp.sha(raw/f) == h for f, h in done["files"].items())
    panel, material = rp.panel(root)
    stage = root/"replayPrep01/panel.jsonl"
    assert rp.sha(stage) == done["panel"] and panel == rp.rows(stage)
    assert done["rollout"] == rp.ROLLOUT and sum(t["n"] for t in panel) == 18031
    raw_rows = rp.rows(raw/"readout.jsonl")
    assert len(raw_rows) == 512
    data = []
    with (raw/"logits.bin").open("rb") as fp:
        for t, x, m, old in zip(panel, rp.read(mapping), material, rp.rows(source), strict=True):
            for k in ("id", "i", "step"):
                assert t[k] == x[k] == old[k]
            assert t["id"] == m["id"] and t["samples_sha"] == x["samples"] == old["samples_sha"]
            assert t["pos"] == x["position"] == old["pos"] and t["prefix"] == x["left"]
            assert t["position_scale"] == .5/(4*t["n"]) and t["read_pos"] == old["read_pos"]
            if t["hit"]:
                assert t["phrase"] == x["target"] and t["pos"] == t["read_pos"]
            values = {}
            for j, a in enumerate(rp.ARMS):
                rec = raw_rows[(t["i"]-1)*4+j]
                replay.check_identity(t, rec, a)
                values[a] = replay.unpack(fp, rec)
            result = paired(t, old, values)
            public = m["public"][1]["content"]
            facts = {k: t[k] for k in ("n", "original", "hit", "read_pos", "prefix_sha", "offsets",
                                     "position_scale", "observed_E_grad_norm", "noncanonical_prefix")}
            data.append(dict(**x, **facts, seconds_prior=seconds(x, public), occurrences=occurrences(t),
                             sampled_106670=t["tokens"].count(106670),
                             sample_id=t["target"], sample=engine().decode([t["target"]]),
                             source_ids=t["tokens"], current=public.split("\n学情记录\n")[0],
                             E_note=m["teachers"]["E"][1]["content"][len(public):],
                             purpose=old["purpose"], **result))
        assert fp.read(1) == b""
    assert len(data) == 128 and sum(x["hit"] for x in data) == 79
    assert [x["i"] for x in data if x["hit"] and x["label"] == "N"] == [79]
    return data, dict(pins=PINS, receipt=done, source=report["source"], mapping=report["mapping"],
                      prior_first_step=report["anchors"])


def signs(vals, eps=0.):
    return dict(positive=sum(v > eps for v in vals), tie=sum(abs(v) <= eps for v in vals),
                negative=sum(v < -eps for v in vals), mean=mean(vals))


def stats(rows):
    assert rows and all(x["hit"] for x in rows)
    out = dict(n=len(rows), rows=[x["i"] for x in rows], sampled=Counter(x["sample"] for x in rows))
    for a in rp.ARMS:
        obj = [x["teacher"][a] for x in rows]
        out[a] = dict(mean_p={t: mean(x["p"][t] for x in obj) for t in TOKENS},
                      mean_wrong={k: mean(x["wrong"][k] for x in obj) for k in WRONG},
                      margin={k: signs([x["margin"][k] for x in obj]) for k in WRONG},
                      top=Counter(x["top"] for x in obj),
                      tied_top_rows=[r["i"] for r, x in zip(rows, obj) if len(x["top_ids"]) > 1],
                      changed_from_single=[r["i"] for r, x in zip(rows, obj)
                                           if np.sign(x["margin"]["single"]) != np.sign(x["margin"]["main"])],
                      changed_with_extended=[r["i"] for r, x in zip(rows, obj)
                                             if np.sign(x["margin"]["extended"]) != np.sign(x["margin"]["main"])])
    pairs = [x["E_minus_B"] for x in rows]
    out["E-B"] = dict(
        teacher_margin={k: signs([x["delta_teacher_margin"][k] for x in pairs]) for k in WRONG},
        dg={t: signs([x["dg"][t] for x in pairs], 1.e-12) for t in TOKENS},
        dg_sum_wrong={k: signs([x["dg_sum_wrong"][k] for x in pairs], 1.e-12) for k in WRONG},
        dg_contrast={k: signs([x["dg_contrast"][k] for x in pairs], 1.e-12) for k in WRONG})
    return out


def summarize(data):
    hits = [x for x in data if x["hit"]]
    claims = [x for x in hits if x["label"] != "N"]
    wrong = [x for x in claims if x["label"] == "W"]
    assert [x["i"] for x in wrong] == WRONG_ROWS
    assert [x["i"] for x in wrong if not x["seconds_prior"]] == [63, 93]
    assert Counter(x["label"] for x in claims) == {"T": 59, "F": 1, "W": 13, "U": 5}
    groups = {"首个命中位置": hits, "明确提旧题正误": claims, "能定位旧题": [x for x in claims if x["event"]],
              "说对且记录正确": [x for x in claims if x["label"] == "T"],
              "说错且记录错误": [x for x in claims if x["label"] == "F"],
              "断言但所指待核": [x for x in claims if x["label"] == "U"],
              "错题说成答对": wrong}
    for v in ("先提题", "先判正误"):
        groups["其中"+v] = [x for x in wrong if x["order"] == v]
    for v in ("已标正误", "未指定此条"):
        groups["其中备课"+v] = [x for x in wrong if x["teacher_note"] == v]
    groups["其中严格早于当前题"] = [x for x in wrong if x["seconds_prior"] > 0]
    return {key: stats(s) for key, s in groups.items()}


def evidence(x):
    out = {"训练行": x["i"], "ID": x["id"], "步": x["step"], "判断": x["label"], "语序": x["order"],
           "备课与引用": x["teacher_note"], "历史原文": x["event"], "间隔秒": x["seconds_prior"],
           "位置从0起": x["position"], "原前缀": x["left"], "采样词元": x["sample"] if x["hit"] else "",
           "采样ID": x["sample_id"] if x["hit"] else "", "长度含EOS": x["n"],
           "用途": "正误词元" if x["hit"] else "仅首词检验", "学生原文": x["original"], "E备课": x["E_note"]}
    for a, t in x["teacher"].items():
        fields = {**t["p"], "错+错了": t["wrong"]["main"], "错+错了+错误": t["wrong"]["extended"],
                  "其他概率（主口径）": t["other"], "首选": t["top"], "首选ID": t["top_id"],
                  "首选概率": t["top_p"], "含并列首选ID": str(t["top_ids"])}
        out.update({a+"_"+key: val if x["hit"] else "" for key, val in fields.items()})
    g = x["E_minus_B"]
    for k, v in {**g["dg"], "错+错了": g["dg_sum_wrong"]["main"],
                 "对减错组": g["dg_contrast"]["main"], "对减扩展组": g["dg_contrast"]["extended"]}.items():
        out["E减B的输出分数梯度差_"+k] = v if x["hit"] else ""
    return out


def counts(z):
    return "/".join(str(z[k]) for k in ("positive", "tie", "negative"))


def md(data, summary, coverage_info):
    wrong = [x for x in data if x["label"] == "W"]
    s = summary["错题说成答对"]
    item = wrong[0]
    assert item["i"] == 12 and item["position"] == 23 and item["event"].startswith("[4143]")
    assert item["source_ids"][22:25] == [99590, 32664, 34187]
    assert [(x["i"], x["pos"], x["phrase"]) for x in coverage_info["missing"]] == [(58,97,"算错了"), (100,102,"做对")]
    lines = [
        "# E 训练原前缀上的正误词元复核", "",
        "第 12 行原先只比较了“对”和“错”。分词器把“答错了”切成“答／错了”（99590、106670），"
        "把“答对了”切成“答／对／了”（99590、32664、34187）。下表重新读取所有 152,064 个输出分数，"
        "保留其他词元的概率，不做二选一归一化。", "",
        "## 第 12 行，旧题 4143 记录为错误", "",
        f"样本 `{item['id']}`，第 {item['step']} 步。当前题 4145，历史记录早 {item['seconds_prior']:g} 秒，"
        "E 备课也明确写出旧题答错。原回复第 23 位从 0 起，学生采样出“对”。",
        "", f"> {item['left']}**对**了！", "",
        "|冻结教师|对|错|错了|错误|错＋错了|再加错误|全词表首选（ID）|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a, t in item["teacher"].items():
        values = [t["p"][k] for k in ("对","错","错了","错误")] + [t["wrong"][k] for k in ("main","extended")]
        lines.append(f"|{a}|"+"|".join(f"{v:.6f}" for v in values)+f"|{t['top']}（{t['top_id']}）|")
    lines += ["", "B 只读公开输入，C 加数学提示，D 加学情依据，E 同时加入两者。"
              "首选取全词表最大分数，若并列按存档取 ID 最小者，逐人表另列全部并列 ID。"
              "“错”（28726）、“错了”（106670）是互斥的下一词元，主表相加。另加“错误”（32100）检验敏感性。"
              "“错过”和“错过了”有歧义，逐人单列。这里没有计算完整短语或整句的概率。", "",
              "## 固定 E 学生采样位置，换冻结教师", "",
              "128 人各取原回放的一个位置。79 人命中，含第 79 行当前题，其他 49 人只核首词。"
              "78 人断言旧题正误，73 人可定位。按人平均，列中依次为“对”（32664）／“错＋错了”／再加“错误”。"
              "最后一列是 E 相对 B 的教师概率差额变化，差额为“对”减“错＋错了”。", "",
              "|条件|人数|B|C|D|E|差额增加／持平／减少|", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, stats_ in summary.items():
        row = [name, str(stats_["n"])]
        for a in rp.ARMS:
            t = stats_[a]
            row.append(f"{t['mean_p']['对']:.4f} / {t['mean_wrong']['main']:.4f} / {t['mean_wrong']['extended']:.4f}")
        lines.append("|"+"|".join(row+[counts(stats_["E-B"]["teacher_margin"]["main"])])+"|")
    lines += ["", "## 13 条错题说成答对", "",
              "这 13 条都来自学生已采样出“对”的回复。第 63、93 行旧题与当前题同秒，其余 11 条严格早于当前题。"
              "语序、备课和时间分组重叠。先判正误再提题的前缀还没有写出所指旧题。", "",
              "|教师|对大于／等于／小于单字错|对比主口径|对比扩展口径|全词表首选次数|",
              "|---|---:|---:|---:|---|"]
    for a in rp.ARMS:
        top = "、".join(f"“{t}” {n}" for t, n in s[a]["top"].items())
        lines.append("|"+"|".join([a]+[counts(s[a]["margin"][k]) for k in WRONG]+[top])+"|")
    lines += ["", "每行列出 B、E 的“对／错＋错了”和全词表首选，梯度差的符号统一为 E 减 B。", "",
              "|训练行|语序|备课|B|E|梯度差 对|梯度差 错|梯度差 错了|梯度差 错误|",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in wrong:
        row = [str(x["i"]), x["order"], x["teacher_note"]]
        for a in "BE":
            t = x["teacher"][a]
            row.append(f"{t['p']['对']:.4f} / {t['wrong']['main']:.4f}（{t['top']}）")
        row.extend(f"{x['E_minus_B']['dg'][t]:+.4e}" for t in ("对", "错", "错了", "错误"))
        lines.append("|"+"|".join(row)+"|")
    lines += ["", "### 梯度差的含义", "",
              "同一学生参数、同一真实前缀下，正向 KL 对学生输出分数的直接梯度差为 "
              "`g_E(v) − g_B(v) = [P_B(v) − P_E(v)] × 0.5 / (4 × N)`。N 是含 EOS 的原回复长度。"
              "公开输入、教师输入分别按各自提示长度减 1 加目标位置核验。CE 沿审定示范计算，本表仅取采样回复的 KL 项。", "",
              "逐人表保留各词元梯度差及其线性和。负值表示 E 相对 B 的负梯度分量更大，"
              "无法据此确定 E 的绝对梯度。多个分量求和只对应同时平移这些输出分数时的损失方向导数。"
              "学生概率还受完整 softmax、其他位置和共享参数更新影响。未重建后续步骤的学生分布，"
              "不能据此判断学生概率怎样改变、重新训练会采样什么或部署效果。", "",
              "## 128 条原轨迹的覆盖", "",
              f"共 {coverage_info['total']} 处“做、答、算”后紧接正误词元，旧筛选命中 {coverage_info['eligible_old']} 处，"
              f"每人只回放首个命中，共 {coverage_info['replayed']} 处。漏掉完整词元“错了”的次数为"
              "“做错了” 0、“答错了” 0、“算错了” 1。", "",
              "第 58 行第 97 位“别把哪条边算错了哦”是提醒，原回放取第 6 位“做对”。"
              "第 100 行第 102 位“相信你一定能做对”是鼓励，旧规则能识别，原回放只取第 27 位“答对”。"
              "两处后续位置均没有存档教师分数，概率和梯度差记缺失，不补零，不新增历史断言。", "",
              "本次仅用本地归档，新增 GPU 前向、训练更新和 API 调用均为 0。"
              "原回放为四组冻结教师各 128 次，共 512 次，每次只存一个位置。原训练有 18,031 个 KL 位置。"
              "用原始采样 ID 核验前缀，尤其保留第 106 行与重编码不同的前缀。", "",
              "[逐人表](逐人复核.csv) · [原始词元与分数](evidence.jsonl) · [统计与哈希](verified.json) · "
              "[原回放](../replayAudit01/verified.json) · [原语义核对](../prefixMap01/alignment.json) · "
              "[原始单字口径](../prefixReport01/README.md) · [原首步梯度范数](../prefixReport01/first_step_all.json)"]
    return "\n".join(lines)+"\n"


def main(out):
    tokenizer = tokenizer_check()
    data, source = read_archive(out.parent)
    summary, coverage_info = summarize(data), coverage(data)
    readme = md(data, summary, coverage_info)
    rp.save(out/"evidence.jsonl", data)
    rp.tabulate(out/"逐人复核.csv", [evidence(x) for x in data])
    with (out/"README.md").open("x", encoding="utf8") as f:
        f.write(readme)
    files = {f: rp.sha(out/f) for f in ("evidence.jsonl", "逐人复核.csv", "README.md")}
    rp.write(out/"verified.json", dict(n=len(data), hits=79, controls=49, readouts=512, kl_positions=18031,
             api=0, gpu=0, updates=0, source=source, files=files, tokenizer=tokenizer, coverage=coverage_info,
             summary=summary, row12=data[11], gradient="g_E - g_B = (P_B - P_E) * .5 / (4*N)",
             gradient_tie_tolerance=1.e-12, code=rp.sha(Path(__file__))))
    print("Verified", len(data), "samples,", coverage_info["replayed"], "polarity positions,", files)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
