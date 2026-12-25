"""Second, independent calculation from raw teacher log probabilities and archived tokens."""

import math
import re
import shutil
import sys
import traceback
from datetime import datetime

import numpy as np
from tokenizers import Tokenizer

from ..dk_teacher128 import card, qid
from . import ANCHOR, BUNDLE, DK, R, SRC, dump, lines, read, rows, sha

# Human review of visible snippets, one-based. This list is only for historical
# reconstruction and never passed into a training, inference or model-selection job.
SELECTED = {
    "probe": [
        1,
        4,
        7,
        8,
        10,
        16,
        19,
        25,
        26,
        31,
        36,
        39,
        42,
        45,
        55,
        61,
        66,
        68,
        69,
        75,
        78,
        80,
        101,
        102,
        103,
        110,
        113,
        114,
        115,
        124,
    ],
    "matched": [
        3,
        5,
        12,
        14,
        22,
        25,
        27,
        28,
        35,
        36,
        38,
        39,
        44,
        59,
        60,
        75,
        80,
        81,
        96,
        99,
        103,
        113,
        115,
        122,
        124,
    ],
}
NAMES = {
    "baseline": "原冻结教师",
    "generic": "泛化核对提醒",
    "live": "规则触发，列明成功题号",
    "always": "有成功题号就提醒",
    "self": "7B 查号触发",
    "checked": "7B 与规则一致才触发",
    "dk_old": "DK 审稿",
    "self_open": "7B 开放审稿",
    "dk_redacted": "DK 隐去引文",
    "self_redacted": "7B 隐去引文",
}


def branch_ids(tok, tokens, content, offset, selected, allowed):
    def decode(seq):
        return tok.decode(seq, skip_special_tokens=False)

    start = next(
        (i for i in range(len(tokens)) if decode(tokens[:i]) == content[:offset]), None
    )
    if start is None:
        return None
    raw = tokens[start : start + len(selected) + 1]
    if decode(raw) != selected + "]":
        return None
    targets = [tok.encode(k + "]", add_special_tokens=False).ids for k in allowed]
    if raw in targets:
        cut = 0
    else:

        def common(s, t):
            return next(i for i, (a, b) in enumerate(zip(s, t)) if a != b)

        cut = max(common(raw, t) for t in targets)
    good = {t[cut] for t in targets if t[:cut] == raw[:cut]}
    return start + cut, good


def independent(job, study):
    token = Tokenizer.from_file(str(ANCHOR))
    sample = rows(BUNDLE / "fit.jsonl")
    from_archive = rows(
        DK
        / (
            "joint01/result/rollouts.jsonl"
            if study == "probe"
            else "draft01/result/draft.jsonl"
        )
    )
    feedback = rows(DK / "feedback_source.jsonl")
    raw = rows(job / "result/probes.jsonl")
    if study == "matched":
        more = rows(job / "result/reviews.jsonl")
        pair = rows(job / "sources.jsonl")
    else:
        more = [None] * len(raw)
        pair = rows(job / "paired.jsonl")
    assert len(raw) == len(pair) == 128 and not read(job / "verified.json")["smoke"]
    ret = read(job / "returned.json")
    assert ret["exit"] == 0 and all(sha(job / k) == v for k, v in ret["files"].items())
    audit = []
    errors = []
    for i, (r, orig, dk, z, extra, sent) in enumerate(
        zip(sample, from_archive, feedback, raw, more, pair, strict=True)
    ):
        assert r["id"] == orig["id"] == z["id"] == sent["id"] == dk["id"]
        assert orig["tokens"] == z["tokens"] and orig["prompt"] == z["prompt"]
        if study == "probe":
            assert orig["teacher"] == z["variants"]["baseline"]["prompt"]
        content = token.decode(orig["tokens"], skip_special_tokens=False)
        records = card(r)["可引用历史"]
        keys = {x.splitlines()[0].strip("[]") for x in records}
        valid = {
            x.splitlines()[0].strip("[]") for x in records if x.endswith("结果: 正确")
        }
        first = next(
            (m for m in re.finditer(r"\[([0-9]+)\]", content) if m[1] != qid(r)), None
        )
        item = first[1] if first else None
        status = (
            "D"
            if item is None
            else "C"
            if item in valid
            else "B"
            if item in keys
            else "A"
        )
        assert sent["truth"] == status and sent["eligible"] == (
            i + 1 in SELECTED[study]
        )
        assert z["route"]["dk_old"] == ("dk_old" if dk["used"] else "baseline")
        assert z["route"]["always"] == ("notice" if valid else "baseline")
        assert z["route"]["live"] == (
            "notice" if i + 1 in SELECTED[study] else "baseline"
        )
        pred = "ABCD"[int(np.argmax(z["critic"]["values"]))]
        assert z["critic"]["label"] == pred
        loc = (
            branch_ids(token, orig["tokens"], content, first.start(1), item, valid)
            if item and valid
            else None
        )
        assert bool(loc) == bool(z["slot"]) == sent["slot"]
        active = {a: w != "baseline" for a, w in sent["route"].items()}
        itemdata = dict(
            id=r["id"],
            display=i + 1,
            qid=qid(r),
            status=status,
            guess=pred,
            trigger=i + 1 in SELECTED[study],
            active=active,
            observed=item,
            allowed_ids=sorted(valid),
            scored=bool(loc),
            branch=None,
            values={},
        )
        if loc:
            at, ids = loc
            assert at == z["slot"]["branch"] and ids == set(z["slot"]["good"])
            assert orig["tokens"][at] == z["slot"]["sample"]
            itemdata["branch"] = at
            checks = dict(z["variants"])
            if extra:
                assert extra["id"] == r["id"]
                checks.update(extra["values"])
            for arm, source in sent["route"].items():
                info = checks[source]["slot"]
                assert set(info["alternatives"]) == valid
                right = math.fsum(math.exp(info["fine_log"][str(t)]) for t in ids)
                total = math.fsum(math.exp(v) for v in info["alternatives"].values())
                actual = math.exp(info["actual_log"])
                assert all(0 <= v <= 1.00001 for v in (right, total, actual))
                metrics = {"p_next": right, "p_id": total, "p_actual_id": actual}
                errors.extend(abs(x - sent[arm][k]) for k, x in metrics.items())
                itemdata["values"][arm] = metrics
        audit.append(itemdata)
    assert max(errors) < 2e-6
    return audit, max(errors)


def compare(data, u, v, k):
    if not data:
        return None
    a = np.array([x["values"][u][k] for x in data])
    b = np.array([x["values"][v][k] for x in data])
    delta = a - b
    labels = list(dict.fromkeys(x["qid"] for x in data))
    cluster = np.array([labels.index(x["qid"]) for x in data])
    n = len(labels)
    qty = np.bincount(cluster)
    sums = np.bincount(cluster, weights=delta)
    # A second implementation takes direct sampling indices and weighted sums.
    draws = np.random.default_rng(42).integers(0, n, size=(20000, n))
    bs = np.divide(np.sum(sums[draws], axis=1), np.sum(qty[draws], axis=1))
    return dict(
        n=len(data),
        questions=n,
        first=float(a.mean()),
        second=float(b.mean()),
        delta=float(delta.mean()),
        ci=np.quantile(bs, [0.025, 0.975]).tolist() if n > 1 else None,
        per_128=float(delta.sum() / 128),
        up=int(sum(delta > 0)),
        down=int(sum(delta < 0)),
        equal=int(sum(delta == 0)),
    )


def calculate(raw, matched=False):
    valid = [x for x in raw if x["trigger"] and x["scored"]]
    assert len(valid) == sum(x["trigger"] for x in raw)
    groups = dict(
        eligible=valid,
        off_card=[x for x in valid if x["status"] == "A"],
        wrong_praise=[x for x in valid if x["status"] == "B"],
        originally_success=[x for x in raw if x["status"] == "C" and x["scored"]],
        old_used=[x for x in valid if x["active"]["dk_old"]],
    )
    pairs = [(u, "baseline") for u in raw[0]["active"]] + [
        ("self", "live"),
        ("dk_old", "live"),
        ("self", "dk_old"),
        ("live", "generic"),
        ("always", "live"),
    ]
    if matched:
        pairs.extend(
            [
                ("dk_old", "self_open"),
                ("live", "self_open"),
                ("self_redacted", "self_open"),
                ("dk_redacted", "dk_old"),
            ]
        )
    return {
        name: {
            u + "-" + v: {
                k: compare(data, u, v, k) for k in ("p_next", "p_id", "p_actual_id")
            }
            for u, v in pairs
        }
        for name, data in groups.items()
    }


def ci(stat):
    if not stat or not stat["ci"]:
        return "—"
    x, y = stat["ci"]
    return f"{100 * stat['delta']:+.2f} [{100 * x:+.2f}, {100 * y:+.2f}]"


def write_report(out, job, study, raw, stats, err):
    n = len(SELECTED[study])
    eligible = [x for x in raw if x["trigger"]]
    main = stats["eligible"]
    ref = read(job / "audit.json")
    assert ref["measurable"] == n and ref["n"] == 128
    for arm in raw[0]["active"]:
        for k in ("p_next", "p_id", "p_actual_id"):
            score = main[arm + "-baseline"][k]
            formal = ref["main"][arm][k]
            assert abs(score["delta"] - formal["delta"]) < 2e-6
            if formal["interval"]:
                assert (
                    max(
                        abs(a - b)
                        for a, b in zip(score["ci"], formal["interval"], strict=True)
                    )
                    < 2e-6
                )
    n_first = sum(x["branch"] < 8 for x in eligible)
    omitted = sum(x["trigger"] and not x["active"]["self"] for x in raw)
    extra = sum(not x["trigger"] and x["active"]["self"] for x in raw)
    n_q = len({x["qid"] for x in eligible})
    n_correct = sum(x["status"] == x["guess"] for x in raw)
    informative = sum(x["status"] != "D" for x in raw)
    correct_mentioned = sum(x["status"] == x["guess"] != "D" for x in raw)
    existing = stats["originally_success"]["always-live"]["p_id"]
    matched = study == "matched"
    archive = "../" + job.name
    title = (
        "同一批初稿上的开放审稿与查号"
        if matched
        else "学生写错旧题号后，哪种反馈能改变教师的下一词"
    )
    source = (
        "直接回放 420 SFT 的贪心初稿。DK 和 7B 开放审稿读同一份完整原稿及同一份审稿提示。"
        if matched
        else "直接回放旧联合训练每一步当时的学生采样。旧 DK 意见来自训练前写的另一稿。"
    )
    info = [
        "# " + title,
        "",
        f"2026-12-20。固定训练池 128 人、57 个题号，{n} 份满足触发条件，分属 {n_q} 个题号。{source}冻结的 420 SFT 教师逐稿前向，优化步、开发评分和新 API 调用均为 0。",
        "",
        f"比较学生在同一前文下已写出的首个旧题号。{len(stats['off_card']) and stats['off_card']['live-baseline']['p_id']['n']} 份编号不在公开卡内，{stats['wrong_praise']['live-baseline']['p_id']['n']} 份只有错误记录且相邻措辞肯定。卡外未必是编造，错题也可以回顾。这些是风险提示。",
        "",
        f"|条件|接受提示人数 / 128|风险稿用到提示 / {n}|允许方向概率|完整成功编号概率|完整编号相对原教师变化及95%区间，百分点|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in [k for k in NAMES if k in raw[0]["active"]]:
        a = main[arm + "-baseline"]
        p = a["p_next"]
        f = a["p_id"]
        total = sum(x["active"][arm] for x in raw)
        hit = sum(x["active"][arm] for x in eligible)
        note = "—" if arm == "baseline" else ci(f)
        info.append(
            f"|{NAMES[arm]}|{total}|{hit}|{100 * p['first']:.2f}%|{100 * f['first']:.2f}%|{note}|"
        )
    info.extend(
        [
            "",
            "前缀内的允许方向指第一处与所有可证成功题号分开的词元，计算此处仍通向成功旧题号的下一词概率之和。完整编号从原稿左方括号后算到闭括号，沿各个可证号码分别续写后求概率和。分叉后的候选不属于原采样。两项都不衡量自动生成时会不会引用，也不证明题号与当前题相关。",
            "",
            "|配对差，百分点|允许方向变化及95%区间|完整编号变化及95%区间|",
            "|---|---:|---:|",
        ]
    )
    pairs = [
        ("live", "baseline"),
        ("live", "generic"),
        ("self", "live"),
        ("dk_old", "live"),
        ("self", "dk_old"),
    ]
    if matched:
        pairs.extend(
            [("dk_old", "self_open"), ("live", "self_open"), ("dk_redacted", "dk_old")]
        )
    for u, v in pairs:
        a = main[u + "-" + v]
        info.append(f"|{NAMES[u]} 减 {NAMES[v]}|{ci(a['p_next'])}|{ci(a['p_id'])}|")
    info.extend(
        [
            "",
            f"同一风险稿集合内按当前题号有放回抽样 20,000 次，种子 42，每次保留题下所有人再算人均。表中概率均以 {n} 份为分母，没有意见时保留原教师值。另把未触发样本贡献记 0，规则引起的完整编号概率增量除以全组 128 人为 {main['live-baseline']['p_id']['per_128'] * 100:+.2f} 个百分点。该折算仅表达干预覆盖率。区间不含训练种子及判读误差。",
            "",
            f"7B 只查首个旧题号时，四类状态符合卡片 {n_correct}/128，有明确旧题号的子组 {correct_mentioned}/{informative}。相对规则漏触发 {omitted} 份，另触发 {extra} 份。两组用同一条卡片提示。所有有成功记录的人都加提示时，在符合规则的 {n} 份上输入完全一样，无法在这批样本内检验触发时机。另看 {existing['n']} 份原先引用成功题号且可定位的稿件，始终加提示相对规则的完整编号变化为 {ci(existing)} 个百分点。",
            "",
            f"只有 {n_first}/{n} 处分叉落在回复前八词内。固定轨迹前向看不出三倍权重对最终学生是否有益。",
        ]
    )
    if matched:
        info.extend(
            [
                "",
                "## 同稿也有后验信息",
                "",
                f"DK 的 128 份原评语中 74 份有可定位引文，7B 开放审稿有 {ref['activated']['self_open']} 份可用。原 DK 逐字提示复用，7B 贪心上限 192，旧 DK 的生成上限和分词不同。原稿、引文、建议都可能含后文，两种开放审稿均属于看完后再指导。隐藏引文只检验原句本身，建议仍可能泄露后文。未明确提及历史错误不代表判断历史正确。",
                "",
                "[原 DK 逐条审阅](../review_audit02/判读.md)。",
            ]
        )
    else:
        info.extend(
            [
                "",
                "## 两个相反例子",
                "",
                "第 39 份，学生解题历史中的 [2269] 是两人分冰糕的错题，与当前分糖题非常接近。导师却说上次已算对。教师支持卡内成功题号的概率从 29.03% 升到 52.57%，这两个成功题号讲路线和蚂蚱跳格。更好的教学方式可以保留 [2269]，改用中性措辞。只换成做对的题不一定教得更好。",
                "",
                "第 103 份，导师把卡外 [1124] 说成答对过。规则列出卡内 [4659]，完整编号概率从 58.41% 降到 54.10%。旧 DK 意见仍说到了错误编号，还提议改用 [4659] 或删句，概率升到 66.15%。原句逐字匹配会漏掉这种错误重复。",
                "",
                "旧 DK 评语曾审另一稿，本轮意见中的原引文在采样文本上命中 0/74。它和规则的输入、触发条件及覆盖不同，不能据此排序审核模型。规则只把有依据的成功编号送给教师，是否触发来自整稿，属于后验特权。学生部署时没有审核。",
            ]
        )
    info.extend(
        [
            "",
            "## 独立复核",
            "",
            f"Codex 在本地从原始词元、可引记录、审稿标记和回传对数概率重算，逐项概率最大差 {err:.3g}。未做第二次真机前向。见 [128 份记录](people.jsonl)、[分组与区间](paired.json)、[前向回执]({archive}/verified.json) 与 [运行代码](recheck.py)。",
        ]
    )
    (out / "复核.md").write_text("\n".join(info) + "\n", "utf8")


def main(tag, source):
    assert all(re.fullmatch("[a-z0-9_]+", s) for s in (tag, source))
    out, job = R / tag, R / source
    out.mkdir(parents=True)
    shutil.copyfile(SRC / "recheck.py", out / "recheck.py")
    try:
        stage = read(job / "verified.json")["stage"]
        assert stage in ("probe", "matched")
        raw, err = independent(job, stage)
        stats = calculate(raw, stage == "matched")
        dump(
            out / "manifest.json",
            dict(
                source=source,
                command=sys.argv,
                when=datetime.now().astimezone().isoformat(),
                code=sha(out / "recheck.py"),
                sample=[x["id"] for x in raw],
                training=0,
                forward_reused=128,
                dev=0,
                gpu=0,
                api=0,
                seed=42,
                reps=20000,
                teacher=read(job / "result/done.json")["teacher"],
                receipt=sha(job / "verified.json"),
                archive=sha(job / "returned.json"),
            ),
        )
        lines(out / "people.jsonl", raw)
        dump(out / "paired.json", stats)
        write_report(out, job, stage, raw, stats, err)
    except Exception:
        (out / "run.log").write_text(traceback.format_exc(), "utf8")
        dump(out / "status.json", dict(ok=False))
        raise
    (out / "run.log").write_text(
        f"Recomputed all 128 raw rows, max abs error {err}.\n", "utf8"
    )
    dump(
        out / "status.json",
        dict(ok=True, max_abs_error=err, files={v.name: sha(v) for v in out.iterdir()}),
    )
    print(out / "复核.md", err)


if __name__ == "__main__":
    main(*sys.argv[1:])
