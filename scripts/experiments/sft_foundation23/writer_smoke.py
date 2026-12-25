"""BUPT short-batch inference process. Never send reference answers to this process."""
import sys,json,os
from pathlib import Path
from model_io import writer
from deploy import complete

if __name__ == "__main__":
    assert os.environ["AUTO_POWEROFF"]=="0"
    pin=json.loads(Path("pin.json").read_bytes())
    batch=[json.loads(x) for x in Path("input.jsonl").read_bytes().splitlines()]
    assert len(batch)==4 and all(set(x)=={"id","public"} for x in batch)
    out=Path("result")
    out.mkdir()
    answer=writer(Path(sys.argv[1]),Path(sys.argv[2]),pin)
    with (out/"answers.jsonl").open("x",encoding="utf8") as f:
        for row in batch:
            y=complete(answer,row["public"])
            print(json.dumps(dict(id=row["id"],**y),ensure_ascii=False),file=f,flush=True)
            print(len(y["ids"]),y["status"],flush=True)
