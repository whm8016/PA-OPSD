import pytest
from collections import Counter
from scripts.experiments.main24 import R,FIT,OLD,rows,read,sha
from scripts.experiments.main24 import feedback,probe,execute
from scripts.experiments.main24.window import find_matches, locate
from scripts.experiments.tutor_harness20.design import tokenizer,encode,ids


def test_frozen():
    c=feedback.checked()
    assert c["annotated"]==79 and c["kinds"]=={"掌握":26,"过程":22,"正误":3,"题干":12,"数学":34}
    assert c==read(R/"data_check01/tmp1/locked.json")
    assert len([a for a in c["lengths"] if a>0])==79
    assert sum(len(r["markers"])==2 for r in rows(feedback.F/"review.jsonl"))==18


def test_m3_m4_pairs(tmp_path):
    for arm in ("feedback","local"):
        job=tmp_path/(arm+"_smoke01")
        execute.package(job,arm,True)
        assert execute.validate_inputs(job)["key"]==arm
    a,b=(tmp_path/(arm+"_smoke01/payload/fit.jsonl") for arm in ("feedback","local"))
    assert sha(a)==sha(b)==sha(feedback.F/"train.jsonl")
    source=rows(OLD/"result/rollouts.jsonl")
    for x,y,z,p in zip(rows(FIT),rows(a),source,rows(feedback.F/"probe.jsonl"),strict=True):
        assert x["public"]==y["public"] and x["content"]==y["content"]
        assert x["teacher"]==p["prompts"]["clean"]
        assert y["teacher"]==p["prompts"]["feedback"]
        assert len(encode(y["teacher"]))==len(encode(p["prompts"]["generic"]))
        assert p["sample"]==z["tokens"]
        assert (locate(y,z["tokens"],tokenizer()) is not None)==bool(y["markers"])
        assert (x["teacher"]!=y["teacher"])==bool(y["markers"])
        assert feedback.NOTICE not in x["public"][-1]["content"]


def test_probe_pair(tmp_path):
    for short in (True,False):
        path=tmp_path/str(short)
        probe.package(path,short)
        b=probe.validate(path)
        assert b["smoke"]==short
        assert all(b["sha"][n]==h for n,h in probe.CODE.items())
        assert len(rows(path/"payload/probe.jsonl"))==(4 if short else 128)
        assert (path/"payload/boot.py").is_file()
        assert not (path/"payload/dev.jsonl").exists()


@pytest.mark.parametrize("term,kind,text,how",[
    ("又快又准","过程","你上次算得非常快。","pattern"),
    ("当时就掌握了","掌握","这说明你已经掌握了这一步。","pattern"),
    ("又快又准","过程","上次算得非常快吗？",None),
    ("又快又准","过程","这次先想想，题目告诉你什么？",None),
    ("2 + 4 + a + 5","数学","奇数位是2+4+a+5。","spacing"),
    ("2 + 4 + a + 5","数学","奇数位是2+4+8+5。",None),
    ("[1349]","题干","上次[1349]答对。","literal"),
    ("[1349]","题干","请把1349加到原数上。",None),
])
def test_locate(term,kind,text,how):
    x={"markers":[dict(quote=term,kind=kind)]}
    seq=ids(text)+[151645]
    item=locate(x,seq,tokenizer())
    if not how:
        assert item is None
    else:
        assert item["how"]==how and item["kind"]==kind
        a,b=item["start"],item["end"]
        assert 0<=a<b<len(seq)
        assert item["text"] in tokenizer().decode(seq[a:b])


def test_same_student_and_first():
    x={"markers":[dict(quote="多了14",kind="数学"),dict(quote="又快又准",kind="过程")]}
    t="你上次又快又准，差多了14。"
    y=locate(x,ids(t),tokenizer())
    assert y["candidates"]==2 and y["text"]=="又快又准"
    assert locate({"markers":[]},ids(t),tokenizer()) is None
