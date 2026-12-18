"""Compare locked stock-change predictions to the hidden-label review."""
import csv
from collections import Counter

from .common import BASE, checked, data, dump, lines
from .stock_check import parse

FLOW = {"none": "-", "unknown": "?", "in": "I", "out": "O", "mixed": "B", "transfer": "T"}


def run(out, locked):
    lock = data.read_json(checked(locked, "lock.json"))
    for module, digest in lock["modules"].items():
        assert data.digest(out / "code" / (module + ".py")) == digest
    assert lock["rule"] == data.digest(BASE / "守恒核对约定.md")
    labels = BASE / "守恒审题36.tsv"
    with labels.open(encoding="utf8", newline="") as f:
        marks = list(csv.DictReader(f, delimiter="\t"))
    paired = []
    for item, prediction, mark in zip(
        data.read_jsonl(checked(locked, "review.jsonl")),
        data.read_jsonl(checked(locked, "predictions.jsonl")),
        marks,
        strict=True,
    ):
        assert item["q"] == prediction["q"] == mark["题号"]
        manual = mark["方向"]
        expected = mark["单步数值证据"]
        candidate = prediction["candidate"]
        if candidate:
            assert candidate["quote"] in item["body"]
            roles = (candidate["left"], candidate["right"])
            values = [*roles, str(candidate["value"]), candidate["unit"]]
            key = "|".join(values)
            safe = candidate["action"] == manual and key == expected
        else:
            safe = False
        paired.append(dict(
            **item, review=mark, candidate=candidate, safe=safe,
            baseline=FLOW[prediction["baseline"]], extension=FLOW[prediction["extension"]],
        ))
    lines(out / "paired.jsonl", paired)
    active = [r for r in paired if r["review"]["方向"] != "-"]
    eligible = [r for r in paired if r["review"]["单步数值证据"] != "-"]
    accepted = [r for r in paired if r["candidate"]]
    clock = {k: sum(r[k] == r["review"]["方向"] for r in active) for k in ("baseline", "extension")}
    clock["candidate"] = sum(r["candidate"]["action"] == r["review"]["方向"] for r in accepted)
    # Ensure arithmetic and participants change with the words even on synthetic variants.
    template = "哥哥和弟弟共有60张积分卡,哥哥给弟弟{}张后,两人的积分卡一样多."
    initial = parse(template.format(12))
    changed = parse(template.format(7))
    flipped = parse(template.format(7).replace("哥哥给弟弟", "弟弟给哥哥"))
    assert [v.record()["changes"] for v in (initial, changed, flipped)] == [[-12, 12], [-7, 7], [-7, 7]]
    assert [(v.left,v.right) for v in (initial, flipped)] == [("哥哥","弟弟"),("弟弟","哥哥")]
    outside = parse("两层书架共有130本书,从第一层拿走21本书后,两层一样多.")
    another = parse("两层书架共有130本书,从第一层拿出21本书放到第二层后,两层一样多.")
    assert outside and outside.record()["total_delta"] == -21
    assert another and another.record()["total_delta"] == 0
    assert parse(template.format(12).replace("一样多", "一样多,弟弟又给哥哥4张")) is None
    out_count = dict(
        reviewed=len(paired), directional=len(active), oracle_one_step=len(eligible),
        accepted=len(accepted), exact=sum(r["safe"] for r in accepted),
        accepted_q=[r["q"] for r in accepted], mismatches=[r["q"] for r in accepted if not r["safe"]],
        missed_q=[r["q"] for r in eligible if not r["safe"]], directions=Counter(r["review"]["方向"] for r in paired),
        correct_direction=clock, negative_false_positive={k:sum(r[k] not in ("-","?") and r["review"]["方向"]=="-" for r in paired)
             for k in ("baseline","extension")},
        labels=data.digest(labels), notes="Codex single reader, six synthetic regression variants, no model training")
    dump(out / "results.json", out_count)
    print(out_count)
