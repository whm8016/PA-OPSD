"""Offline audit of original function, payload and content grades. No credentials."""

from pathlib import Path
import hashlib, json, sys
import numpy as np
from collections import Counter
from .pack import rows, load, write, dump, digest, ROOT
from ..tutor_handoff.pack import G
from ..tutor_handoff.prepare import DIMS, BUNDLE, code
from ..tutor_signal.score import boot
from ..study_cards.harness.cross_scores import bounds,KEYS

FIELDS = DIMS + ["overall_score"]


def avg(s):
    return sum(s[k] for k in DIMS) / 4 if s else None


def checklog(root,pilot=False):
    p = root / "prep01"
    auth = load(root / "authorization.json")
    assert digest(p / "manifest.json") == auth["manifest"]
    for f, h in load(p / "manifest.json")["hashes"].items():
        assert digest(Path(f)) == h
    cfg = load(p / "config.json")
    texts = {x["hash"]: x for x in rows(p / "texts.jsonl")}
    assert len(texts) == 181
    old = {
        r["id"]: r for r in rows(G / "evaluation/scores.jsonl") if r["arm"] == "uniform"
    }
    for h, t in texts.items():
        assert h == code(t["id"], t["content"])
        if t["score"]:
            assert t["score"] == old[t["id"]]["content_scores"]
            t.update(origin="cached", reason=old[t["id"]].get("reason", ""))
        else:
            t.update(origin="pending", reason="")
    base = root / "content"
    slots = [load(f) for f in sorted((base / "slots").glob("*.json"))]
    if pilot:slots=slots[:1]
    assert [v["slot"] for v in slots] == list(range(1, len(slots) + 1))
    assert len(slots) <= auth["cap"] == 140
    calls = {}
    graded = {}
    phases = {}
    for f in sorted(base.glob("*/config.json")):
        d = f.parent
        if pilot and d.name!="pilot01":continue
        stage = load(f)
        assert all(stage[k] == a for k, a in cfg.items()) and stage["hidden"]
        assert stage["script"] == digest(Path(__file__).with_name("judge.py"))
        assert stage["approval"] == digest(root / "authorization.json")
        phase = load(d / "status.json")
        attempts = rows(d / "calls.jsonl")
        good = rows(d / "scores.jsonl") if (d / "scores.jsonl").exists() else []
        assert phase["planned"] == len(attempts) == len(rows(d / "todo.jsonl"))
        assert phase["success"] == len(good)
        phases[d.name] = phase
        for a in attempts:
            j = a["slot"]
            assert j not in calls and slots[j - 1]["stage"] == d.name
            assert all(slots[j - 1][k] == a[k] for k in ("i", "id", "hash", "slot"))
            x = texts[a["hash"]]
            assert x["id"] == a["id"] and x["i"] == a["i"] and not x["score"]
            if a.get("model"):
                assert a["model"] == cfg["judge"] and a["status"] == 200
            calls[j] = a
        for s in good:
            j = s["slot"]
            assert j not in graded and all(
                calls[j][k] == s[k] for k in ("i", "id", "hash")
            )
            graded[j] = s
    assert set(calls) == set(range(1, len(slots) + 1))
    if not pilot:assert {x["hash"] for x in slots} == {h for h, t in texts.items() if not t["score"]}
    sys.path.insert(0, str(BUNDLE / "upstream"))
    import compute_ai_tutor_eval_metrics as grader

    gold = {v["_key"]: v["content"] for v in rows(BUNDLE / "gold.jsonl")}
    g = grader.GradeConfig(cfg["judge"], 0, 2500, 1, False)

    # Replace the entire network call by a byte-for-byte request check and raw stored text.
    def replay(**kw):
        assert kw.pop("max_retries") == 1 and not kw.pop("debug")
        body = {k: kw[k] for k in ("model", "messages", "temperature")}
        body.update(
            response_format={"type": "json_object"},
            max_tokens=kw["max_completion_tokens"],
            thinking={"type": "disabled"},
        )
        assert (
            hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()
            == slot["payload"]
        )
        return a["raw"]

    grader.chat_completion_with_retry = replay
    for slot in slots:
        j = slot["slot"]
        a = calls[j]
        t = texts[slot["hash"]]
        if "raw" not in a:
            assert j not in graded
            continue
        score, reason, err = grader._grade_content_with_gpt(
            g, grader._norm_text(t["content"]), grader._norm_text(gold[t["id"]])
        )
        if j not in graded:
            assert err or score is None
            continue
        assert not err and score == graded[j]["score"] and reason == graded[j]["reason"]
        assert t["origin"] == "pending" and all(1 <= score[k] <= 5 for k in FIELDS)
        t.update(score=score, origin="new", slot=j, reason=reason)
    usage = {
        k: sum((a.get("usage") or {}).get(k, 0) for a in calls.values())
        for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
    }
    report = dict(
        endpoint=cfg["endpoint"],
        judge=cfg["judge"],
        upstream=cfg["upstream"],
        phases=phases,
        used=len(calls),
        status=Counter(str(x.get("status")) for x in calls.values()),
        with_usage=sum(bool(x.get("usage")) for x in calls.values()),
        usage=usage,
        origins=Counter(t["origin"] for t in texts.values()),
    )
    return texts, report


def measure(data,coefs):
    a=np.array([bounds(t,coefs) for t in data])
    q=[t['q'] for t in data]
    return dict(means=[a[:,i].mean(0).tolist() for i in range(2)],
        intervals=[[boot(q,a[:,0,k])[1],boot(q,a[:,1,k])[2]] for k in range(6)],
        up=int((a[:,0,4]>0).sum()),down=int((a[:,1,4]<0).sum()),
        equal=int(((a[:,1,4]==0)&(a[:,0,4]==0)).sum()),
        uncertain=int((a[:,0,4]!=a[:,1,4]).sum()))

def run(out,pilot):
    out.mkdir()
    root=ROOT/'tutor_scope_20261216_r1'
    texts,report=checklog(root,pilot)
    dump(out/'usage.json',report)
    write(out/'audited.jsonl',list(texts.values()))
    print(report)
    if pilot:
        assert report['used']==1 and report['origins']['new']==1
        return
    plan=rows(root/'prep01/plan.jsonl')
    gold={t['i']:t for t in rows(root/'tally01/base.jsonl')}
    data=[]
    for t in plan:
        scores={h:texts[h]['score'] for h in set(t['actions'].values())}
        assert all(texts[h]['i']==t['i'] for h in scores)
        x=gold[t['i']]
        data.append(dict(i=t['i'],q=t['q'],scores=scores,source=t['actions'],cuts=t['cuts'],m=x['m'],h=x['h']))
    assert len(data)==52 and len(set(t['q'] for t in data))==39
    write(out/'paired.jsonl',data)
    methods=list(data[0]['source'])
    means={k:measure(data,{k:1}) for k in methods}
    comparisons={}
    base=rows(ROOT/'tutor_switch_20261216_r1/score02/six.jsonl')
    by_id={x['i']:x for x in data}
    full=[]
    for t in base:
        if t['i'] in by_id:
            x=by_id[t['i']]
            assert x['scores'][x['source']['original']]==t['score']['uniform']
            full.append(x)
        else:
            full.append(dict(i=t['i'],q=t['q'],source={k:'keep' for k in methods},scores={'keep':t['score']['uniform']}))
    assert len(full)==140
    for k,other in [('early','neutral'),('early','original'),('neutral','original'),('peer','original'),
            ('peer','frozen'),('peer','plain'),('peer','random'),('peer','early'),('plain','early'),('frozen','early')]:
        res=measure(data,{k:1,other:-1})
        res['different']=sum(t['source'][k]!=t['source'][other] for t in data)
        res['full']=measure(full,{k:1,other:-1})
        comparisons[k+'-'+other]=res
        print(k,other,np.round([v[4] for v in res['means']],5),np.round(res['intervals'][4],5),res['up'],res['equal'],res['down'])
    report=dict(axes=KEYS,means=means,all140={k:measure(full,{k:1}) for k in methods},pairs=comparisons,
        cap=140,manifest=digest(root/'prep01/manifest.json'),checks={f.name:digest(f) for f in out.iterdir()},entry=digest(Path(__file__)))
    dump(out/'results.json',report)

if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ['pilot','full']
    run(Path(sys.argv[1]),sys.argv[2]=='pilot')
