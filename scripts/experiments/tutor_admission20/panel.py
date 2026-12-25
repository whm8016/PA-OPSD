"""Bind the complete complement of E source clusters before looking at any replies."""

from collections import Counter, defaultdict
from datetime import datetime
import re, json, hashlib
from . import (
    SFT,
    GROUND,
    RAW,
    ITEMS,
    INDEX,
    SOURCE,
    SOURCE_IDS,
    PINS,
    TARGET_IDS,
    TARGET_PUBLIC,
    BUNDLE,
    DK,
    digest,
    rows,
    sha,
)
from ..tutor_evolve20.lesson import IDS, REF, fold, messages, prompt, template

ARMS = ("public", "generic", "lesson")


def header(s):
    q = REF.fullmatch(s.splitlines()[0])[1]
    when = s.split("时间: ")[-1].splitlines()[0]
    result = s.split("结果: ")[-1]
    assert result in {"正确", "错误"}
    datetime.fromisoformat(when)
    return dict(q=q, t=when, result=result)


def clean(item):
    """The same removal as dk_teacher128.build, without using its multi-split loader."""
    pub = item["public"]
    text = pub[1]["content"]
    head, rest = text.split("\n学情记录\n", 1)
    card, tail = rest.split("\n预测诊断", 1)
    local = json.loads(card)
    assert tail.splitlines()[0] == "：" + item["prediction"]
    current = header(head.removeprefix("当前题\n"))
    prior = local["可引用历史"]
    old = [header(v) for v in prior]
    assert all(x["t"] < current["t"] for x in old)
    selected = [s for s, r in zip(prior, old, strict=True) if r["q"] != current["q"]]
    local["可引用历史"] = selected
    fresh = (
        head
        + "\n学情记录\n"
        + json.dumps(local, ensure_ascii=False)
        + "\n预测诊断"
        + tail
    )
    if len(selected) == len(old):
        assert fresh == text
    return (
        dict(
            id=item["id"],
            prediction=item["prediction"],
            public=[pub[0], dict(role="user", content=fresh)],
        ),
        current,
        selected,
        len(old) - len(selected),
    )


def original(msg):
    past, tail = msg.split("\n\n### CURRENT QUESTION\n", 1)
    assert past.startswith("### INTERACTION HISTORY\n")
    cur = tail.split("\n\n### MEMORY QUERIES\n", 1)[0]
    past = past.removeprefix("### INTERACTION HISTORY\n")
    history = re.split(r"\n\n(?=\[\d+\]\n)", past)
    assert len(history) == 199 and "\n\n".join(history) == past
    return history, cur


def eligibility(meta, prior, bank, clusters, words=()):
    # A witness is unavailable if either the current or cited item (including
    # same-template cluster aliases) occurs in the admissible target history.
    target = {meta["qid"], *(v["q"] for v in prior if v["t"] < meta["time"])}
    canonical = {clusters[q] for q in target}
    relevant = {}
    approved = []
    for w in bank:
        veto = []
        if w["id"].split("||")[0] == meta["id"].split("||")[0]:
            veto.append("person")
        if clusters[w["qid"]] in canonical:
            veto.append("source_current")
        if clusters[w["old"]] in canonical:
            veto.append("source_old")
        if any(w["template"] in template(s) for s in words):
            veto.append("same_phrase")
        relevant[str(w["i"])] = veto
        if not veto:
            approved.append(w)
    # Reuse E's disjoint-stem, distinct-phrase, two-claim eligibility test.
    # No target draft is available or needed before a one-shot response.
    held = dict(
        id=meta["id"],
        i=meta["i"],
        qid=meta["qid"],
        cluster=meta["cluster"],
        stem="",
        truth=dict.fromkeys(target - {meta["qid"]}),
        draft="",
        online="",
    )
    chosen = fold(held, approved)
    return dict(
        sources=chosen["sources"],
        veto=relevant,
        eligible=chosen["eligible"],
        witnessed=chosen["active"],
    )


def classify(history):
    per_q = defaultdict(list)
    for x in history:
        per_q[x["q"]].append(x)
    return {
        k: ("mixed" if len({v["result"] for v in vs}) > 1 else vs[0]["result"])
        for k, vs in per_q.items()
    }


def bind():
    for p, h in PINS.items():
        assert sha(p) == h, p
    clusters = {x["q"]: x["cluster"] for x in rows(ITEMS)}
    index = {x["sample_id"]: x for x in rows(INDEX)}
    raw = {
        x["sample_id"]: x["messages"][1]["content"]
        for x in rows(RAW)
        if x["split"] == "train"
    }
    pool = rows(SFT)
    assert (
        len(raw)
        == len(index)
        == len(pool)
        == len({x["id"].split("|")[0] for x in pool})
        == 420
    )
    assert set(raw) == set(index) == {x["id"] for x in pool}
    assert all(
        all(x[k] == v for k, v in y.items())
        for x, y in zip(rows(GROUND), pool, strict=True)
    )
    original_fit = rows(BUNDLE / "fit.jsonl")
    src = {x["id"]: x for x in original_fit}
    source_ids = rows(SOURCE_IDS)
    assert [x["id"] for x in source_ids] == list(src) and digest(list(src)) == IDS
    assert len(src) == 128 and set(src) <= set(raw)
    people = {x.split("||")[0] for x in src}
    seen = {v["qid"] for v in source_ids}
    seen_clusters = {clusters[q] for q in seen}
    assert len(people) == 128 and len(seen) == 57 and len(seen_clusters) == 53
    witnesses = rows(SOURCE)
    assert [x["i"] for x in witnesses] == [4, 11, 24, 35, 37, 79, 89]
    drafts = rows(DK / "draft01/result/draft.jsonl")
    for w in witnesses:
        i = w["i"]
        assert drafts[i]["id"] == w["id"] == source_ids[i]["id"]
        assert w["quote"] in drafts[i]["content"] and w["cluster"] == clusters[w["qid"]]
        assert w["old"] in REF.findall(w["quote"])
        assert classify([header(u) for u in clean(src[w["id"]])[2]])[w["old"]] == "错误"
    excluded = Counter()
    changed = []
    cases = []
    public = []
    jobs = []
    all_items = set()
    source_projection = []
    for pos, old in enumerate(pool):
        row, now, body, removed = clean(old)
        if removed:
            changed.append(pos)
        sid = row["id"]
        q = now["q"]
        when = now["t"]
        all_items.add(q)
        assert index[sid]["current"] == q and index[sid]["cutoff"] == when
        if sid.split("||")[0] in people:
            assert (
                sid in src
                and row["public"] == src[sid]["public"]
                and row["prediction"] == src[sid]["prediction"]
            )
            assert groups_equal(sid, q, source_ids, clusters)
            source_projection.append(sid)
            excluded["same_student"] += 1
            continue
        if q in seen:
            excluded["same_qid"] += 1
            continue
        if clusters[q] in seen_clusters:
            assert q == "5105" and clusters[q] == clusters["5052"]
            excluded["same_cluster"] += 1
            continue
        history, current = original(raw[sid])
        assert header(current) == now
        assert (
            row["public"][1]["content"].split("\n学情记录\n")[0] == "当前题\n" + current
        )
        events = [header(u) for u in history]
        assert all(v["t"] <= when and v["q"] in clusters for v in events)
        assert all(u in history for u in body)
        visible = [header(u) for u in body]
        assert all(z["t"] < when and z["q"] != q for z in visible)
        stats = classify(visible)
        label_set = {z["result"] for z in visible}
        category = (
            "mixed_card"
            if len(label_set) == 2
            else "only_wrong"
            if "错误" in label_set
            else "only_right"
            if label_set
            else "empty"
        )
        meta = dict(
            id=sid,
            i=len(cases),
            original_i=pos,
            qid=q,
            time=when,
            cluster=clusters[q],
            events=events,
            history_sha=hashlib.sha256("\n\n".join(history).encode()).hexdigest(),
            same_time=sum(v["t"] == when for v in events),
            visible=visible,
            status=stats,
            category=category,
            removed=removed,
        )
        strict = eligibility(meta, events, witnesses, clusters)
        card_only = eligibility(meta, visible, witnesses, clusters)
        active = bool(body and strict["witnessed"])
        # Crucially, all three arms use PUBLIC. Joint teacher material, reference
        # answers and diagnostic labels are absent from the jobs.
        chats = messages(row["public"], row["public"], active)
        chats = {a: chats[a] for a in ARMS}
        ps = {a: prompt(c) for a, c in chats.items()}
        lens = {a: len(k) for a, k in ps.items()}
        assert lens["generic"] == lens["lesson"] == lens["public"] + 38 * active
        assert all(
            v[0] == row["public"][0]
            and v[1]["content"].startswith(row["public"][1]["content"])
            for v in chats.values()
        )
        assert max(lens.values()) + 192 <= 32768
        public.append(row)
        cases.append(
            dict(
                **meta,
                active=active,
                strict=strict,
                card_only=card_only,
                prompt_lengths=lens,
            )
        )
        jobs.append(dict(i=meta["i"], id=sid, chats=chats, prompts=ps))
    assert len(all_items) == 112 and len({clusters[q] for q in all_items}) == 107
    assert (
        len(cases) == 147
        and len(set(m["qid"] for m in cases))
        == len({m["cluster"] for m in cases})
        == 54
    )
    assert len(source_projection) == 128 and set(source_projection) == set(src)
    assert (
        digest([z["id"] for z in cases]) == TARGET_IDS
        and digest(public) == TARGET_PUBLIC
    )
    assert dict(excluded) == dict(same_student=128, same_qid=144, same_cluster=1)
    assert changed == [90, 148, 190, 207, 346, 387]
    for i in range(0, len(jobs), 12):
        batch = jobs[i : i + 12]
        width = max(len(p) for x in batch for p in x["prompts"].values())
        for j in batch:
            j.update(width=width, batch=i // 12)
    desc = describe(cases, witnesses, clusters)
    desc.update(
        excluded=dict(excluded),
        changed=changed,
        source_public_matches=len(source_projection),
        batch_sizes=[len(jobs[i : i + 12]) for i in range(0, len(jobs), 12)],
    )
    return desc, cases, public, jobs, witnesses, clusters


def groups_equal(sid, q, old, clusters):
    v = next(x for x in old if x["id"] == sid)
    return v["qid"] == q and v["cluster"] == clusters[q]


def describe(cases, bank, clusters):
    out = dict(
        n=len(cases),
        questions=len({v["qid"] for v in cases}),
        clusters=len({v["cluster"] for v in cases}),
        active=sum(v["active"] for v in cases),
        categories=dict(Counter(v["category"] for v in cases)),
        ties=sum(v["same_time"] for v in cases),
        ties_people=sum(v["same_time"] > 0 for v in cases),
        prior=sum(len(v["events"]) - v["same_time"] for v in cases),
        visible=dict(Counter(u["result"] for v in cases for u in v["visible"])),
        conflicts=[
            (v["i"], v["original_i"], q)
            for v in cases
            for q, s in v["status"].items()
            if s == "mixed"
        ],
        changed_target=[v["original_i"] for v in cases if v["removed"]],
        public=TARGET_PUBLIC,
        ids=TARGET_IDS,
        witness_distribution={
            k: dict(Counter(str(len(v[k]["sources"])) for v in cases))
            for k in ("strict", "card_only")
        },
        overlap={},
    )
    assert out["active"] == 131 and out["ties"] == 178 and out["prior"] == 29075
    assert out["conflicts"] == [(104, 315, "3254")]
    out["conflicts"] = [list(x) for x in out["conflicts"]]
    assert out["changed_target"] == [90, 148, 207]
    assert out["categories"] == dict(
        empty=16, mixed_card=102, only_right=28, only_wrong=1
    )
    assert out["visible"] == dict(正确=200, 错误=142)
    assert out["witness_distribution"] == {
        "strict": {"5": 66, "4": 55, "3": 17, "2": 9},
        "card_only": {"5": 125, "4": 22},
    }
    for scope in ("current", "visible", "public", "prior"):
        arr = []
        for x in cases:
            items = {x["qid"]} if scope != "visible" else set()
            if scope in ("visible", "public"):
                items.update(z["q"] for z in x["visible"])
            if scope == "prior":
                items.update(z["q"] for z in x["events"] if z["t"] < x["time"])
            arr.append(items)
        out["overlap"][scope] = {}
        for kind, keys in (
            ("current", ["qid"]),
            ("citation", ["old"]),
            ("either", ["qid", "old"]),
        ):
            group = {w[k] for w in bank for k in keys}
            hits = [
                i
                for i, qs in enumerate(arr)
                if {clusters[z] for z in qs} & {clusters[z] for z in group}
            ]
            out["overlap"][scope][kind] = dict(
                exact=sum(bool(group & qs) for qs in arr),
                clusters=len(hits),
                indices=hits,
            )
    return out
