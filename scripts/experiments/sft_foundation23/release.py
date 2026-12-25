"""Local release of a verified V4 parent or continuation, with generation limit and deployment checks recorded."""
import sys,zipfile,shutil,hashlib
from .common import *
from .deploy import verify_release,LIMIT
from .grade import source

def run(out,tag):
    original=V/"release01/SFT420-teaching-v4"
    base=verify_release(original)
    lock=read(R/"lock01/verified.json")
    assert base["sha256"]==lock["initial"]==V4_SHA and base["protocol"]==lock["protocol"]
    assert LIMIT==lock["dev_cap"]==384
    assert tag in {"v4_public","mix01","v4cycle02e2","v4cycle02e3","v4cycle02e4"}
    first=tag=="v4_public"
    name="SFT420-V4-E1" if first else "SFT420-V4-E1-plus128" if tag=="mix01" else "SFT420-V4-E"+tag[-1]
    root=out/name
    root.mkdir()
    for path in ("bundle","adapter","src"):
        (root/path).mkdir()
    for path,hash_ in lock["bundle"].items():
        f=original/"bundle"/path
        assert sha(f)==hash_
        shutil.copyfile(f,root/"bundle"/path)
    shutil.copyfile(original/"example.jsonl",root/"example.jsonl")
    # Keep a readable snapshot of the inference wrapper. It still depends on the project and the verified base.
    for key in ("deploy.py","model_io.py","base_verification.json"):
        shutil.copyfile(SRC/key,root/"src"/key)
    result=V4 if first else R/(tag+"_formal/result")
    for file in ["adapter_config.json","adapter_model.safetensors","README.md"]:
        shutil.copyfile(result/"adapter"/file,root/"adapter"/file)
    val=read(R/("v4val01" if first else tag)/"verified.json")
    assert sha(root/"adapter/adapter_model.safetensors")==val["adapter"]
    if not first:
        receipt=read(result.parent/"verified.json")
        assert val["train_receipt"]==receipt
        assert receipt["dev"]==140 and not receipt["empty"]
        base.update(sha256=receipt["adapter"],manifest=sha(R/(tag+"_formal_input/config.json")),deterministic=True)
    dump(root/"adapter/harness.json",base)
    responses=rows(source(tag))
    assert len(responses)==140 and all(x["tokens"][-1] in EOS and x["content"].strip() and len(x["tokens"])<=LIMIT for x in responses)
    pack=dataset("M" if tag=="mix01" else "V4")
    assert sha(pack/"dev.jsonl")==sha(dataset("V4")/"dev.jsonl")
    origin=V/"pack01/v4/sft420.jsonl"
    assert sha(origin)==read(V/"train01_formal/config.json")["files"]["sft420.jsonl"]
    lineage=[dict(sha256=V4_SHA,base=BASE,training=sha(origin),n=420,steps=105)]
    if not first:
        tags=["mix01"] if tag=="mix01" else ["v4cycle02e"+str(j) for j in range(2,int(tag[-1])+1)]
        for t in tags:
            a=read(R/(t+"_formal/verified.json"))
            assert a["parent"]==lineage[-1]["sha256"]
            lineage.append(dict(sha256=a["adapter"],base=a["parent"],training=sha(R/(t+"_formal_input/train.jsonl")),n=a["fit"],steps=a["updates"]))
    assert lineage[-1]["sha256"]==base["sha256"]
    dump(root/"protocol.json",dict(profile=lock["profile"],bound=base,weights=lineage,batch=1,
        greedy=True,limit=LIMIT,EOS=sorted(EOS),teacher=False,student_prompt=sha(pack/"dev.jsonl"),
        readout=sha(source(tag)),n=140,complete=140,tag=tag))
    info="按 V4 训练 420 人一轮，105 步。" if first else (
         "按 V4 训练 420 人一轮后，用其中 128 人更换示范再训 32 步。探索组不作纯 420 人轮次对照。" if tag=="mix01" else
         "按 V4 每轮训练 420 人，共 "+tag[-1]+" 轮。每轮独立重建优化器。")
    content=f"""# {name}

{info}文件只含 LoRA、配套检索与诊断模型、匿名格式示例和调用代码快照，不含基座或裁判。此版本需要项目工作区及同版本依赖。权重首 8 位 {base['sha256'][:8]}，Harness 首 8 位 {base['protocol'][:8]}。

## 在工作区复验

在 D:/OPSD 根目录，使用本项目受信的模型文件和环境。输入示例 example.jsonl 仅供格式检查。每行包含当前题 question_info 和按官方顺序排列的 history_info。时间戳相同保留官方前缀顺序。不要附加金标、备课材料、期望回复或评分。默认只构建模型请求，不产生训练更新。

```powershell
$p='{root.as_posix()}'
$o=Join-Path (Split-Path $p -Parent) ('inference_'+(Get-Date -Format yyyyMMdd_HHmmss_fff))
New-Item -ItemType Directory -Path $o | Out-Null
python -B -X utf8 -m scripts.experiments.sft_foundation23.deploy --package $p --input "$p/example.jsonl" --output "$o/request.jsonl"
```

实际生成在具备上述代码的 CUDA 环境用相同入口，并追加 --base 加本机上已核验的 Qwen2.5-7B-Instruct 目录。完整参数及数据指纹在 protocol.json 中。正式评测单条贪心，最多 384 词元。默认返回完整、空答或截断状态。只有遇到结束符且内容非空才能取到正式回复。测试和正式评测均不启用 --retry-truncated。在线可选复跑同一前缀至 768 词元，复跑前缀变化时拒绝返回。

## 使用边界

构卡需要与训练相同的规则和五折训练后在全训练池拟合的部署模型。history_info 是当时可见、有序的前缀。卡片可能漏掉跨标签的相似题。checks 是提示复核的线索。完整结束也可能混淆历史正误、题面条件或解法，未经核实不得把模型陈述当作事实。实验仅开发集 140 人，未启封封存集。
"""
    (root/"README.md").write_text(content,encoding="utf8")
    manifest={f.relative_to(root).as_posix():sha(f) for f in sorted(root.rglob("*")) if f.is_file()}
    dump(root/"checksums.json",manifest)
    assert verify_release(root)==base
    package=out/(name+".zip")
    with zipfile.ZipFile(package,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as f:
        for k in [*manifest,"checksums.json"]:f.write(root/k,name+"/"+k)
    with zipfile.ZipFile(package) as archive:
        for key,expected in dict(manifest,**{"checksums.json":sha(root/"checksums.json")}).items():
            with archive.open(name+"/"+key) as z:assert hashlib.file_digest(z,"sha256").hexdigest()==expected
        assert len(archive.namelist())==len(manifest)+1
    receipt=dict(name=name,tag=tag,protocol=base,files=len(manifest),zip=sha(package),package=sha(root/"checksums.json"),
          steps=sum(item["steps"] for item in lineage),source=sha(Path(__file__)),n=140,api=0)
    dump(out/"verified.json",receipt)
    print(receipt)
if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
