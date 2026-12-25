import json
from pathlib import Path
from ..history_retrieval420 import live_gpu as gpu
from ..history_retrieval420.live_gpu import read, rows, sha, dump
from ..tutor_evolve20.lesson import prompt, engine, encode

B = Path("outputs/pa_opsd")
V = B / "teaching_v4_sft420_20261223_r1"
O = B / "pi_trial22_20261222_r1"
R = B / "sft_foundation23_20261223_r1"
SRC = Path(__file__).parent
REF = B / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle/gold.jsonl"
BASE = "a09a35458c702b33eeacc393d103063234e8bc28"
EOS = {151645,151643}
V4 = V / "train01_formal/result"
A = O / "queue01_A_fit/result"
V4_SHA = "8618589cd03e00b78522101ced1e9109430f35f98a5468ce6e16e5a60da95246"
A_SHA = "b3fa9bdacea6f0da73ed4781e55e943345a14f85a4a0f5fd0460648e2122d339"
ENV = "env PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "

def dataset(variant):
    if variant not in ("A","V4","M"):
        raise ValueError("Unknown SFT path")
    return R/("transfer01" if variant=="M" else "pack02")/variant

def save(p,data):
    with p.open("x",encoding="utf8") as f:
        for x in data:
            print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)

def bind(port):
    uuid = read(R/"access01/status.json")[str(port)]["device"]
    assert gpu.device(port)==uuid
    gpu.device=lambda p:uuid if p==port else None
    gpu.ROOT=R
    gpu.FOLDER="opsd-bupt/runs/"+R.name
    return uuid

def remote(p):
    return "$HOME/opsd-bupt/runs/"+p.relative_to(B).as_posix()

def gold():
    assert sha(REF)=="9bcc08c3085372c139f58184d79e2d440e9f62220df8ff5393edbf1e39151e50"
    g={x["_key"]:x for x in rows(REF)}
    assert len(g)==140
    return g

def oracle(x,g):
    import copy
    entry=copy.deepcopy(x)
    txt=entry["public"][1]["content"]
    start,tail=txt.rsplit("预测诊断：",1)
    assert tail.splitlines()[0]==x["prediction"] and tail.splitlines()[-1]=="请直接写教学反馈。"
    entry["prediction"]=g["diagnosis"]
    entry["public"][1]["content"]=start+"预测诊断："+g["diagnosis"]+"\n教学策略："+g["strategy"]+"\n请直接写教学反馈。"
    assert (entry==x)==(g["diagnosis"]==x["prediction"])
    return entry
