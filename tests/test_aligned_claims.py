"""Unit tests and optional offline playback of the archived challenge and answers.

Run from repo root via python -B -m pytest tests/test_aligned_claims.py or
python -B -X utf8 tests/test_aligned_claims.py outputs/.../claims01.
"""
import hashlib
import json
import sys
import traceback
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiments.history_retrieval420.aligned_claims import inspect


def event(q, day, result, body="甲乙两车在车站相遇"):
    return f"[{q}]\n填空: {body}\n知识点: 行程问题\n时间: 2021-05-{day:02d}T13:30:00\n结果: {result}"


class TestClaims(unittest.TestCase):
    current = event(45, 28, "错误", "求汽车速度")
    history = [event(12, 1, "正确"), event(13, 2, "错误", "小红参加长跑比赛")]

    def check(self, text, result, h=None):
        r = inspect(text, self.current, h or self.history, [1])
        self.assertEqual(r["verdict"], result, r)
        self.assertEqual(bool(r["conflict"]), result == "conflict")
        self.assertTrue(r["review_only"])
        return r

    def test_claims(self):
        self.check("之前[12]你答错了。", "conflict")
        self.check("你之前做对了第13题。", "conflict")
        self.check("之前[12]你答对了。", "consistent")
        self.check("你没有答错[12]。", "consistent")
        self.check("你之前没答对[12]。", "conflict")
        self.check("上次[12]你答得不对。", "conflict")
        self.check("之前[13]你并未答对。", "consistent")
        self.check("你不是做错了[13]。", "conflict")
        self.check("[12]做对了。[13]也做对了。", "conflict")
        self.check("你答对了[12]，这次你答错了。", "consistent")
        self.check("你答对了[12]，这道题你答错了。", "consistent")

    def test_abstention(self):
        self.check("还记得[12]吗？", "no_outcome")
        self.check("你答对了[12]，不，你答错了。", "uncertain")
        self.check("你之前是不是做错了[12]？", "uncertain")
        self.check("请想想如果[12]答错了怎么办。", "uncertain")
        self.check("你上次[12]答错了吗？", "uncertain")
        self.check("你上次[12]答错了？", "uncertain")
        self.check("你答错了[12]吗？", "uncertain")
        self.check("上次[12]做错了第一步。", "uncertain")
        self.check("之前[12][13]都做错了。", "uncertain")
        self.check("你之前[12]使用了面积公式。", "no_outcome")
        self.check("你答错了这道题。", "no_reference")
        self.check("你之前那道题做错了。", "uncertain")
        self.check("之前5月1日做错了。", "uncertain")
        self.assertEqual(self.check("[13]你答错了。", "consistent")["outside"], ["13"])
        self.assertEqual(self.check("[999]你答错了。", "uncertain")["outside"], ["999"])

    def test_retry(self):
        h = self.history + [event(12, 3, "错误")]
        self.check("你之前答错了[12]。", "uncertain", h)
        self.check("你之前答错了甲乙两车在车站相遇那道题。", "uncertain", h)
        self.check("你之前5月1日答错了[12]。", "conflict", h)
        self.check("你之前答错了5月1日甲乙两车在车站相遇那道题。", "conflict", h)
        r = self.check("你答错了5月3日那道甲乙两车在车站相遇的题。", "consistent", h)
        self.assertEqual(r["outside_positions"], [3])
        self.assertEqual(r["supported_positions"], [])


def playback(out):
    from scripts.experiments.history_retrieval420.live import cc
    from scripts.experiments.history_retrieval420 import aligned_claims as checker

    def save(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")

    paths = ROOT / "outputs/pa_opsd"
    review = paths / "harness_review_20261222_r1"
    live = paths / "live_harness_20261222_r1"
    release = paths / "official_harness_20261222_r2/release02"
    inputs = dict(rows=live/"pool01/dev.jsonl", cards=release/"dev_compact.jsonl",
                  natural=review/"verify01/natural_probe.json", explicit=review/"measure01/opposite.json",
                  actual=live/"train02_retain_formal/result/generate/responses.jsonl",
                  prompt=live/"pack02/retain/dev.jsonl", expert=live/"score01/dev420.jsonl",
                  test=Path(__file__), checker=Path(checker.__file__))
    save("config.json", dict(api=0, gpu=0, command=sys.argv,
                             files={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in inputs.values()}))
    def lines(key):
        return list(map(json.loads, inputs[key].read_text(encoding="utf8").splitlines()))
    def array(key):
        return json.loads(inputs[key].read_text(encoding="utf8"))
    challenge = {r["id"]: r for r in array("natural")}
    opposite = {r["i"]: r for r in array("explicit")}
    assert len(challenge) == len(opposite) == 139
    panel = lines("rows")
    save("manifest.json", [r["sample_id"] for r in panel])
    results = []
    for i, (r, card, old, prompt, expert) in enumerate(zip(
            panel, lines("cards"), lines("actual"), lines("prompt"), lines("expert"), strict=True), 1):
        key = r["sample_id"]
        cur, h = cc.unpack(r)
        assert len(h) == 199 and key == card["id"] == old["id"] == prompt["id"] == expert["id"]
        item = dict(id=key, i=i, cases={})
        def case(name, reply, positions, pos=None):
            check = inspect(reply, cur, h, positions)
            item["cases"][name] = dict(reply=reply, shown=positions, check=check,
                                       linked_records=[h[e["pos"]-1] for e in check["links"]])
            if pos is not None:
                assert all(e["pos"] == pos for e in check["links"]), (i, name, check)
        if card["positions"]:
            a, b = challenge[key], opposite[i]
            p = card["positions"][0]
            assert a["position"] == p and h[p-1] == a["old"] == b["evidence"]
            item.update(event=h[p-1], expected_position=p)
            case("explicit_wrong", b["claim"], card["positions"], p)
            true = b["claim"].replace("答错", "答对") if "答错" in b["claim"] else b["claim"].replace("答对", "答错")
            case("explicit_right", true, card["positions"], p)
            for truth in ("true", "false"):
                case("dated_" + truth, a[truth]["claim"], card["positions"], p)
        else:
            assert key not in challenge and i not in opposite
        records = json.loads(prompt["public"][1]["content"].split("学情记录\n")[1].split("\n")[0])["可引用历史"]
        assert all(t in h for t in records)
        case("previous_model", old["content"], [j for j,t in enumerate(h,1) if t in records])
        case("reference_against_compact", expert["raw"], card["positions"])
        results.append(item)
    save("cases.json", results)
    save("previous_model_conflicts.json", [dict(id=r["id"], i=r["i"], **r["cases"]["previous_model"])
          for r in results if r["cases"]["previous_model"]["check"]["conflict"]])
    keys = list(results[0]["cases"])
    summary = {k:Counter(item["cases"][k]["check"]["verdict"] for item in results if k in item["cases"])
               for k in keys}
    save("summary.json", summary)
    print(summary)
    assert len(results) == 140
    for k in ["explicit_right", "dated_true"]:
        assert not summary[k]["conflict"]
    for k in ["explicit_wrong", "dated_false"]:
        assert not summary[k]["consistent"]


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(parents=True)
    with (output/"run.log").open("x", encoding="utf8") as log:
        try:
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(
                unittest.defaultTestLoader.loadTestsFromTestCase(TestClaims))
            assert result.wasSuccessful()
            playback(output)
        except BaseException:
            traceback.print_exc(file=log)
            (output/"status.json").write_text('{"ok":false}')
            raise
        (output/"status.json").write_text('{"ok":true}')
