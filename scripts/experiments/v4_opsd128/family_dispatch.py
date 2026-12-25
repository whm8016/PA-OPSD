"""Existing hidden queue entry. Run after devRead01 on the cleared lane."""
from pathlib import Path
import sys
from . import dev_readout_dispatch as cli
from . import family_forward as f
from ..tutor_evolve20.lesson import prompt,encode,engine

n=f.n
d=f.d
TOKEN_HASH="e607e97933b01c26d4a8eb0ad9be7723a57a8ec75c66e6c472b7127f520b8bbe"
LABEL_HASH="e244c743abf6f6c8d492c78ec842ad7f4bf798ac6ccb64f3e453463907ba4942"


def decode(i):
    if i>=f.TOKENIZER:
        return f"<reserved:{i}>"
    return engine().decode([i],skip_special_tokens=False)


def files_and_spec(root):
    files=cli.public_files(root)
    files["manifest.json"]=root/"devRead01/manifest.json"
    assert cli.read(files["manifest.json"])==cli.manifest(root)
    assert {k:cli.sha(v) for k,v in files.items()}==cli.read(root/"devRead01_gpu/config.json")["files"]
    files.update({"fit.jsonl":root/"materials03/fit.jsonl","family_forward.py":Path(f.__file__)})
    assert cli.sha(files["fit.jsonl"])==n.FIT
    for k,v in files.items():
        if k.endswith(".py"):
            compile(v.read_bytes(),k,"exec")
    names=f.labels(decode)
    data,links=f.plans(n.rows(files["fit.jsonl"]),n.rows(files["dev.jsonl"]),prompt,encode)
    assert n.bind(data)==TOKEN_HASH and n.bind(names)==LABEL_HASH
    natural=root/"natural01_gpu/result"
    assert cli.sha(natural/"tokens.json")==cli.read(natural/"done.json")["files"]["tokens.json"]
    assert cli.read(natural/"tokens.json")=={k:data["natural"][k] for k in ("prompts","suffixes")}
    spec=dict(files={k:cli.sha(v) for k,v in files.items()},tokens=TOKEN_HASH,labels=names)
    return files,spec,data,links


def require_previous(root,data):
    for job in ("natural01","devRead01"):
        assert (root/job/"exit.txt").read_text(encoding="utf8").strip()=="0"
        result=root/(job+"_gpu")/"result"
        record=cli.read(result/"done.json")
        assert record["mode"]=="full" and record["api"]==record["updates"]==0
        assert all(cli.sha(result/k)==h for k,h in record["files"].items())
        if job=="devRead01":
            assert record["parent"]==n.WEIGHT and n.bind(cli.read(result/"tokens.json"))==n.bind(data["dev"])
        else:
            assert record["adapter"]==n.WEIGHT and record["fit"]==n.FIT


def launch(out,port):
    assert __debug__
    root,uuid=cli.init(out,port)
    assert cli.read(root/"access02/status.json")[str(port)]["device"]==uuid
    files,spec,data,_=files_and_spec(root)
    require_previous(root,data)
    files["family_pin.json"]=out/"family_pin.json"
    n.write(files["family_pin.json"],spec)
    hashes={k:cli.sha(v) for k,v in files.items()}
    cli.dump(out/"plan.json",dict(port=port,uuid=uuid,files=hashes,parent=n.WEIGHT,
        entry=cli.sha(Path(__file__)),students=[128,140],events=[450,522],arms=[n.ARMS,d.ARMS],
        mode="full",batch=8,updates=0,api=0,score_rows=4878,scored=4932))
    cmd=f"""{cli.gpu.PY} -B -m zipfile -e code.zip .
{cli.ENV}{cli.gpu.PY} -B -u family_forward.py --base {cli.gpu.BASE} --out result --sha {hashes['family_pin.json']}"""
    folder=cli.gpu.launch(port,out.name+"_gpu",files,cmd)
    received=cli.read(folder/"done.json")
    assert received["parent"]==n.WEIGHT and received["updates"]==received["api"]==0
    assert received["script"]==hashes["family_forward.py"] and received["signature"]==hashes["family_pin.json"]
    assert received["rows"]==4878 and received["scored"]==4932 and received["labels"]==spec["labels"]
    assert all(cli.sha(folder/k)==h for k,h in received["files"].items())
    cli.dump(out/"received.json",received)


if __name__=="__main__":
    launch(Path(sys.argv[1]),int(sys.argv[2]))
