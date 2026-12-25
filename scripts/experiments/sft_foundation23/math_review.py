"""Local secondary review, grounded in raw first replies. This is not a LongTutor judge."""
import sys
import re
from .review import get
from .common import *
from collections import Counter

def main(out,tag):
    records=get(tag)
    notes={}
    for line in (out/"marks.txt").read_text("utf8").splitlines():
        if not line.strip():continue
        k,mark,reason=line.split(" ",maxsplit=2)
        assert int(k) not in notes and 1<=int(k)<=140
        assert mark in ("E","U","D","ED","UD") and reason
        notes[int(k)]=(mark,reason)
    for x in records:
        label,note=notes.get(x["i"],("",""))
        x.update(math_error="E" in label,concern="U" in label,offered_answer="D" in label,
            note=note,image_placeholder=bool(re.search(r"question_\d+-image_\d+",x["q"])))
    save(out/"review.jsonl",records)
    count={k:sum(t[k] for t in records) for k in ("math_error","concern","offered_answer","image_placeholder")}
    print(tag,count)
    dump(out/"verified.json",dict(n=len(records),tag=tag,counts=count,notes=sha(out/"marks.txt"),rows=sha(out/"review.jsonl"),
            code=sha(Path(__file__)),api=0,notes_only=True,unmarked_is_not_proof=True))
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
