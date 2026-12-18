from choices import *
from tokenizers import Tokenizer
from teach_check import ids
import json
PROMPTS2={"ask":"让学生先说。只提出一个具体问题，留给学生自己找关键关系。不要先说方法、算式或答案。",
          "hint":"让老师先说。先给出一条具体关系，然后只问学生紧接着的一步。不要说第二步或最终答案。"}

def install2(row,arm):
    s,u=row["public"]
    base=u["content"].removesuffix("请直接写教学反馈。")
    task=PROMPTS2[arm]
    system=s["content"]+"现在只写课堂对话中老师的一次发言。"+task
    user=base+"只写这一次发言，不列步骤，不编造图中数据。若提旧题，只联系本题用得上的一步，成绩以记录为准。不要用泛泛的表扬开场。"+task+"问完立即停笔。"
    return dict(row,public=[dict(s,content=system),dict(u,content=user)])

if __name__=="__main__":
    assert sys.argv[1].isidentifier()
    src=BASE/"choices02";out=BASE/sys.argv[1];out.mkdir()
    save(out/"status.json",dict(status="running"))
    try:
        tok=Tokenizer.from_file(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")
        conf=json.loads((src/"config.json").read_text("utf8"))
        for f in ["samples","pilot_policy","dev_policy","dev","pilot"]:
            p=src/(f+".jsonl");assert sha(p)==conf["files"][p.name]
            shutil.copyfile(p,out/p.name)
        for stage in ["pilot","dev"]:
            data=read(src/(stage+".jsonl"))
            a,b=[[install2(r,k) for r in data] for k in ("ask","hint")]
            diff=set(len(ids(x["public"],tok))-len(ids(y["public"],tok)) for x,y in zip(a,b))
            print(stage,len(a),diff)
            assert diff=={0}
            for k,z in zip(("ask","hint"),(a,b)):dump(out/(stage+"_"+k+".jsonl"),z)
        conf["prompts"]=PROMPTS2;conf["revision"]=sha(BASE/"指令修订.md")
        conf["files"]={f.name:sha(f) for f in out.glob("*.jsonl")}
        save(out/"config.json",conf)
        shutil.copyfile(__file__,out/"choices_v2.py")
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("All policy files unchanged. Lengths matched.",encoding="utf8")
    save(out/"status.json",dict(status="done"))
