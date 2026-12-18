"""Separate recent successes from the number of practice opportunities, in the locked folds."""
import time
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from . import SEED, BASE
from .common import checked, data, dump, lines, public
from .predict_history import columns, model
from .state import event, valid, recent

DRAWS = 64
RATES = np.array([2, 4, 6, 8])
EXPOSURE = np.array([0, 1, 3, 5, 7, 9])


def scramble(y, free, masks, rng):
    """Each draw is one shared permutation for all four windows of one prefix."""
    baseline = np.broadcast_to(y, (DRAWS, len(y)))
    shuffled = baseline.copy()
    if free.sum() > 1:
        shuffled[:,free] = rng.permuted(baseline[:,free], axis=1)
    assert np.all(shuffled.sum(1) == y.sum())
    assert np.array_equal(shuffled[:,~free], baseline[:,~free])
    return (1 + shuffled @ masks.T)/(2 + masks.sum(1))


def rewrites(now, old, original, index):
    assert np.allclose(original, recent(now, old), rtol=0, atol=1e-13)
    y = np.array([v.ok for v in old], dtype=np.int32)
    masks = np.zeros((4,len(old)), dtype=np.int32)
    for j, n in enumerate((5,20,50)):
        masks[j,-n:] = 1
    masks[3] = [int(x.date.date() == now.date.date()) for x in old]
    assert np.allclose((1+y@masks.T)/(2+masks.sum(1)), original[RATES])
    free = np.array([not (x.tags & now.tags) for x in old], dtype=bool)
    strict = scramble(y, free, masks, np.random.default_rng([SEED,index,0]))
    broad = scramble(y, np.ones(len(y),dtype=bool), masks, np.random.default_rng([SEED,index,1]))
    return strict, broad, int(free.sum())


def run(out, folder, fit, inventory, mode, smoke=None):
    assert mode in ("smoke","full")
    full = mode == "full"
    config = data.read_json(checked(folder,"counts.json"))
    reference = data.read_json(checked(fit,"settings.json"))
    assert reference["source"] == folder
    receipt = dict(folder=folder, fit=fit, inventory=inventory, draws=DRAWS, seed=SEED,
                   plan=data.digest(BASE/"近期表现核对约定.md"), source=data.digest(out/"code"/"chronology.py"),
                   columns=EXPOSURE.tolist(), shuffled=RATES.tolist())
    assert data.digest(out/"code"/"predict_history.py") == data.digest(BASE/fit/"code"/"predict_history.py")
    dump(out/"settings.json",receipt)
    if full:
        assert data.read_json(checked(smoke,"settings.json")) == receipt
        assert len(data.read_jsonl(checked(smoke,"gradients.jsonl"))) == 1
    meta = data.read_jsonl(checked(folder,"samples.jsonl"))
    prefixes = data.read_jsonl(checked(folder,"prefix.jsonl"))
    labels = data.read_jsonl(checked(folder,"outcomes.jsonl"))
    targets = np.array([x["y"] for x in labels])
    groups = data.read_jsonl(checked(fit,"samples.jsonl"))
    reference = {r["index"]: r for r in data.read_jsonl(checked(fit,"predictions.jsonl"))}
    items = {r["q"]: r for r in data.read_jsonl(checked(inventory,"items.jsonl"))}
    text = np.asarray([items[r["q"]]["body"] for r in meta], dtype=object)
    features = np.load(checked(folder,"features.npy"), allow_pickle=False)
    ix = columns(config["dims"])
    histories = public()
    cache = {}
    rows, grads = {}, []
    start = time.monotonic()
    active = groups if full else groups[:1]
    lines(out/"samples.jsonl",active)
    for j, cell in enumerate(active):
        tr, te = np.array(cell["train"]), np.array(cell["test"])
        k = cell["feature_variant"]
        assert max(meta[i]["date"] for i in tr) < min(meta[i]["date"] for i in te)
        for field in ("cluster","student","q"):
            assert not {meta[i][field] for i in tr} & {meta[i][field] for i in te}
        tf = TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True)
        tr_text, te_text = tf.fit_transform(text[tr]), tf.transform(text[te])
        scale = StandardScaler().fit(features[tr,k])
        def design(words, values, add):
            score = scale.transform(values)
            return hstack([words, score[:,ix["hist"]]*0.3, score[:,ix["recent"]][:,add]*0.3], format="csr")
        record = {}
        predictions = {}
        for name, cols in (("volume", EXPOSURE), ("window", np.arange(10))):
            tr_x = design(tr_text, features[tr,k], cols)
            te_x = design(te_text, features[te,0], cols)
            fitted, p, g = model(tr_x, targets[tr], te_x)
            record[name], predictions[name] = g, p
        base = np.array([reference[i]["p"]["window"] for i in te])
        assert np.allclose(base, predictions["window"], atol=1e-7, rtol=1e-7)
        grads.append(dict(key=cell["key"], arms=record, max_replay_error=float(abs(base-predictions["window"]).max())))
        # 'window' is the final fit. Alter four rates at inference; keep *all* other inputs fixed.
        slope = 0.3*fitted.coef_[0,-10:][RATES]/scale.scale_[ix["recent"]][RATES]
        intercepts = fitted.decision_function(te_x)
        for t, idx in enumerate(te):
            index = int(idx)
            r = meta[index]
            student = r["student"]
            assert index not in rows and reference[index]["key"] == cell["key"]
            assert reference[index]["student"] == student == labels[index]["student"]
            assert r["q"] == reference[index]["q"] == labels[index]["q"]
            if student not in cache:
                cache[student] = [event(v,jj) for jj,v in enumerate(histories[student-1][2],1)]
            now = event(histories[student-1][2][r["pos"]-1], r["pos"], hidden=True)
            assert now.q == r["q"] and now.date.isoformat() == r["date"] and now.ok is None
            old = valid(now, cache[student])
            assert [v.pos for v in old] == prefixes[index]["positions"]
            original = features[index,0,ix["recent"]]
            strict,broad,num = rewrites(now,old,original,index)
            report = dict(index=index,key=cell["key"],student=student,q=r["q"],eligible=num,volume=float(predictions["volume"][t]),
                          window=float(predictions["window"][t]))
            for name, rates in (("strict",strict), ("broad",broad)):
                delta = rates - original[RATES]
                prob = expit(intercepts[t] + delta @ slope)
                changed = np.any(np.abs(delta)>1e-12,axis=1)
                assert np.allclose(prob[~changed],base[t],rtol=1e-7,atol=1e-7)
                if t == 0 or not full:
                    # Independent sparse prediction, with no reuse of the linear shortcut.
                    batch = np.repeat(features[index:index+1,0],DRAWS,axis=0)
                    batch[:,ix["recent"].start+RATES] = rates
                    test = design(te_text[[t]*DRAWS],batch,np.arange(10))
                    assert np.allclose(fitted.predict_proba(test)[:,1],prob,rtol=1e-11,atol=1e-12)
                report[name] = dict(changes=int(changed.sum()),probabilities=prob.tolist())
            rows[index] = report
        if (j+1)%25 == 0:
            print(j+1,len(rows),round(time.monotonic()-start,1))
    if full:
        assert sorted(rows)==sorted(reference)
    lines(out/"predictions.jsonl",[rows[i] for i in sorted(rows)])
    lines(out/"gradients.jsonl",grads)
    print("predictions",len(rows),len(grads),max(v["max_replay_error"] for v in grads))
