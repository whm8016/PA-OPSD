"""Check stages without changing old results. Index previous outputs only."""
from pathlib import Path
import hashlib
from collections import Counter
from . import ROOT
from ...tutor_repair.task import add, read, write


def sha(file):
    h=hashlib.sha256()
    with file.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def run(out):
    index=[]
    exceptions=[]
    code_count=file_count=0
    labels={"quote_panel01":"已换标点再跑","feature_smoke01":"供者列缺失",
        "tests02":"测试分词器替身不支持所需接口","mech_short01":"重载精度有差异，未更新",
        "mech_short02":"一次更新，权重丢弃","mech_short03":"两次独立更新，一致，均丢弃",
        "mech_gen1_01":"验收未通过，废弃","verify_mech_gen1_01":"首步未精确重现",
        "judge03":"读稿一版，复核用 judge04","judge05":"可见正误与同文异判复查，见 judge06",
        "view01":"历史标签顺序修正，见 view02","view_check01":"旧版检查，见 view_check02",
        "readout_audit01":"补充去填空算式后的重复题筛查，见 readout_audit02",
        "delivery01":"Unicode 负号和 ASCII 负号的格式差异，见 delivery02",
        "handoff01":"已恢复使用，见后续交接"}
    for p in ROOT.glob("*/config.json"):
        root=p.parent
        if root==out:continue
        name=root.name
        conf=read(p)
        st=read(root/"status.json")
        assert st["status"] in ("done","failed") and conf["api"]==0
        assert ("failed"==st["status"])==bool(st["code"])
        for folder,entries in ((root,st["files"]),(root/"code",conf["code"])):
            for file,h in entries.items():
                path=folder/file
                if not path.is_file() or sha(path)!=h:
                    exceptions.append((name,str(path.relative_to(root))))
        file_count+=len(st["files"])
        code_count+=len(conf["code"])
        cmd=" ".join([conf["module"],name,*conf["args"]])
        index.append(dict(name=name,status=st["status"],started=conf["started"],finish=st["finish"],
           command=cmd,files=len(st["files"]),code=len(conf["code"]),index_sha=sha(root/"status.json"),
           note=labels.get(name,"")))
    lines=["# 运行与复查索引","", "日期采用本机时间。每个阶段保留 config.json、run.log、status.json 和当次代码。下列命令为历史实参，前缀为 `python -B -X utf8 -m scripts.experiments.study_cards.math_teacher`。复跑需要新目录并更新依赖名。远程步骤仅在实例有效且安排好 GPU 时启动。", "",
           "进程成功只表示程序执行完毕。被否决的训练、试读版和替换前的面板均不用于最终比较。连接试探单列为 handshake01 至 handshake06，未计入下表。此处校验已登记的清单，远端产物逐项核对另见 handoff02。","",
           "|时间|阶段与运行实参|状态|备注|","|---|---|---|---|"]
    for i in sorted(index,key=lambda a:(a["started"],a["name"])):
        add(out/"samples.jsonl",i)
        lines.append(f'|{i["started"][11:19]}|[`{i["command"]}`](../{i["name"]}/config.json)|[{i["status"]}](../{i["name"]}/status.json)|{i["note"]}|')
    (out/"运行索引.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    report=dict(stages=len(index),counts=Counter(x["status"] for x in index),
         code=code_count,files=file_count,mismatches=exceptions,api=0)
    write(out/"checks.json",report)
    print(report)
    assert not exceptions
