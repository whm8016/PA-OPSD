"""Reconcile the frozen GPU outputs, scoring input, local reader and paired analysis."""
from pathlib import Path
import sys
from lxml import html
from .common import ROOT, B, PIN, dump, save, rows, sha, read


def run(out):
    src = ROOT / "full01_21647/result/responses.jsonl"
    grade = ROOT / "content01/all.jsonl"
    merged = ROOT / "combined01/students.jsonl"
    page = ROOT / "html02/index.html"
    upstream = B / "diagnosis_privilege_20261208_r3/data/official/upstream/compute_ai_tutor_eval_metrics.py"
    files = [src, grade, merged, page, upstream, ROOT/"README.md", ROOT/"combined01/report.json",
             ROOT/"exposure01/对照.md", ROOT/"verify01/verified.json",
             Path("docs/LongTutor_学情卡与历史检索实验记录.docx")]
    dump(out/"config.json", dict(inputs={str(f):sha(f) for f in files}, script=sha(Path(__file__)), api=0))
    run = read(ROOT/"watch_full01_21647/verified.json")
    assert run["hash"] == sha(src)
    receipt = run["receipt"]
    assert receipt["adapter"] == PIN and receipt["before"] == receipt["after"]
    assert receipt["grad"] == receipt["trainable"] == receipt["updates"] == 0
    assert sha(upstream) == read(ROOT/"content01/config.json")["sha"]
    assert sha(merged) == read(ROOT/"combined01/status.json")["students"]
    assert sha(page) == read(ROOT/"html02/status.json")["sha"]
    assert sha(files[-1]) == read(Path(".codex_tmp/forward140_02/published.json"))["saved"]
    for name in ("watch_full01_21647", "rebuild01", "lineage01", "content01", "reparse02",
                 "extra_reparse01", "target02", "paired01", "combined01", "verify01", "unit01",
                 "masked03", "prefix01", "cite01", "exposure01", "sensitivity01", "html02", "browser02"):
        assert (ROOT/name/"exit.txt").read_text().strip() == "0", name
    raw = {(r["id"],r["arm"]):r for r in rows(src)}
    scored = {(r["id"],r["arm"]):r for r in rows(grade)}
    assert len(raw) == len(scored) == 280 and set(raw) == set(scored)
    articles = html.fromstring(page.read_text(encoding="utf8")).xpath("//article")
    manifest = rows(ROOT/"freeze01/manifest.jsonl")
    checked = []
    unchanged = 0
    for i, (person, row, item) in enumerate(zip(manifest, rows(merged), articles, strict=True)):
        assert person["id"] == row["id"] and row["i"] == i+1
        assert item.get("id") == f"s{i+1}"
        cards = {v.get("data-arm"):v for v in item.xpath(".//div[@data-arm]")}
        assert set(cards) == {"old","new","retain","retrained"}
        for arm, card in cards.items():
            reply = row["arms"][arm]
            assert reply["content"] == card.xpath('.//pre[@class="reply"]')[0].text_content()
            boxes = card.xpath("./details")
            assert boxes[-2].find("pre").text_content() == reply["reason"]
            assert boxes[-1].find("pre").text_content() == "\n\n".join(
                z["role"]+"\n"+z["content"] for z in reply["public"])
            if arm in ("old", "new"):
                k = row["id"],arm
                a, b = raw[k], scored[k]
                assert a["i"] == b["i"] == i and a["content"].strip()
                assert a["content"] == reply["content"] and a["prediction"] == reply["prediction"]
                # Official _norm_text for nonempty str, preserved unmodified on disk.
                assert " ".join(a["content"].strip().split()) == b["pred"]
                assert b["result"]["scores"] == reply["scores"]
                unchanged += int(a["content"] == b["pred"])
        checked.append(dict(i=i+1, qid=row["qid"], arms=len(cards), paired_scores=2))
    assert len(checked)==140
    save(out/"checked.jsonl",checked)
    report = dict(panel=len(checked), scores=len(scored), identical_before_normalization=unchanged,
                  whitespace_only=len(raw)-unchanged, raw_mismatch=0, official_normalized_mismatch=0,
                  html_prompt_reply_reason_matches=sum(x["arms"] for x in checked), updates=0, api=0)
    dump(out/"status.json",report)
    print(report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
