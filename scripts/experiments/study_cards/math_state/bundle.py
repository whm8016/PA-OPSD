"""Only forward inputs leave the PC. No IDs, targets, previous answers or API credentials."""
import hashlib,shutil,json,sys
from pathlib import Path
from . import HERE,BASE

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def pack(run,panel):
    d=BASE/run
    d.mkdir(exist_ok=True)
    src=BASE/panel
    meta=json.loads((src/"binding.json").read_text(encoding="utf8"))
    assert meta["parent"]=="fe59a5ec2d40608ff06d9c10a81a6104cacdacaadb8816e227f29c0d12a731a2"
    assert sha(BASE/"第一问约定.md")==meta["rubric"]
    for mode,n in (("pilot",16),("rest",168)):
        f=src/(mode+".jsonl")
        assert sha(f)==meta["files"][f.name]
        rows=[json.loads(x) for x in f.read_text(encoding="utf8").splitlines()]
        assert len(rows)==n
        with (d/f.name).open("x",encoding="utf8",newline="\n") as handle:
            for row in rows:
                stripped={k:row[k] for k in ("i","arm","order","prediction","public","prompt")}
                text=json.dumps(stripped,ensure_ascii=False)
                assert "||" not in text and row["id"] not in text
                print(text,file=handle)
    shutil.copyfile(HERE/"gpu.py",d/"gpu.py")
    shutil.copyfile(BASE.parent/"diagnosis_privilege_20261208_r3/data/base_verification.json",d/"pin.json")
    info=dict(panel=panel,worker=sha(d/"gpu.py"),plan=meta["rubric"],
        files={s:sha(d/s) for s in ("pin.json","pilot.jsonl","rest.jsonl")})
    info["files"].update({"adapter_model.safetensors":meta["parent"],
        "adapter_config.json":"21ba033f0270e68a3be3bfd3eed1615db8af3af7c02cddd4238674f036cb99bc"})
    with (d/"inputs.json").open("x",encoding="utf8") as f:json.dump(info,f,indent=2)
    print("packaged",run,sha(d/"inputs.json"))
if __name__=="__main__":pack(*sys.argv[1:])
