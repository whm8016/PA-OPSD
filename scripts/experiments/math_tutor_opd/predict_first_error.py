"""Apply a frozen trajectory head to a student's public math solution."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F

from .human_step_features import Reader, WEIGHT, sha
from .prefix_readout import first_stop
from .stop_map import stop_masses


ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/"outputs/math_tutor_opd/stop_trajectory_20261212_r1"
CAL=RUN.parent/"completed_solution_20261212_r1/calibration.json"
SEEDS=(20261212,20261213,20261214)


def read_json(path):
    return json.loads(path.read_bytes())


def load_policy(seed, mode):
    lock_file=RUN/"frozen_01/lock.json"
    lock_digest=sha(lock_file)
    if read_json(RUN/"scores_01/status.json")["main_lock"]!=lock_digest:
        raise ValueError("policy thresholds differ from the verified scoring run")
    lock=read_json(lock_file)
    fit=RUN/f"seed_{seed}/formal"
    head_file=fit/"online.pt"
    digest=sha(head_file)
    if digest!=lock["weights"][str(seed)]["online"] or digest!=read_json(fit/"receipt.json")["weights"]["online"]:
        raise ValueError("trajectory head differs from its training or calibration receipt")
    head=torch.load(head_file,map_location="cpu",weights_only=True)
    if mode=="submitted":
        prediction_lock=CAL.parent/"stepverify_frozen/lock.json"
        recorded=read_json(CAL.parent/"stepverify_scores/summary.json")
        if recorded["lock_sha"]!=sha(prediction_lock) or read_json(prediction_lock)["calibration"]!=sha(CAL):
            raise ValueError("submission calibration differs from the verified predictions")
        calibration=read_json(CAL)
        if calibration["base"]!=lock_digest:
            raise ValueError("submission readout belongs to a different head set")
        value=calibration["intercept"]["online"]
    else:
        value=lock["thresholds"]["online"]["t"]
    return head,value,digest


def validate_record(record):
    if not isinstance(record,dict) or not {"question","steps"}<=record.keys() or record.keys()-{"id","question","steps"}:
        raise ValueError("expected question and steps, with optional id")
    question=record["question"]
    if not isinstance(question,str) or not question.strip():
        raise ValueError("question must contain text")
    steps=record["steps"]
    if not isinstance(steps,list) or not steps or any(not isinstance(s,str) or "\n" in s or "\r" in s for s in steps):
        raise ValueError("steps must be a nonempty list of individually numbered step strings")
    return question,steps


@torch.inference_mode()
def predict(reader,head,record,mode,calibration):
    question,steps=validate_record(record)
    def probabilities(prefix):
        hidden,raw,_=reader.steps(question,prefix)
        x=F.normalize(hidden.float(),dim=1)
        z=raw+F.linear(x,head["weight"],head["bias"]).flatten()
        return expit(z.double().numpy())
    if mode=="submitted":
        p=probabilities(steps)
        masses=stop_masses(p,calibration)
        position=int(np.argmax(masses))
        details={"logit_bias":calibration,"position_probabilities":np.exp(masses).tolist()}
    elif mode=="live":
        p=[]
        for i in range(1,len(steps)+1):
            current=float(probabilities(steps[:i])[-1])
            p.append(current)
            if current<calibration:break
        position=first_stop(p,calibration)
        details={"threshold":calibration}
    else:
        raise ValueError("unknown readout")
    result={"first_error":position,"step_text":steps[position-1] if position else None,
            "observed_steps":len(p),"continue_probabilities":list(map(float,p)),**details}
    if "id" in record:result["id"]=record["id"]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True,help="UTF-8 JSON Lines with question and steps")
    parser.add_argument("--mode",choices=("live","submitted"),required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    args=parser.parse_args()
    torch.set_num_threads(4)
    head,value,digest=load_policy(args.seed,args.mode)
    reader=Reader(ROOT/".codex_tmp/skywork_prm_719b56b")
    with args.input.open(encoding="utf-8-sig") as file:
        for n,line in enumerate(file,1):
            if not line.strip():continue
            try:
                output=predict(reader,head,json.loads(line),args.mode,value)
            except (ValueError,TypeError) as e:
                raise ValueError(f"invalid input at line {n}: {e}") from e
            output.update(readout=args.mode,seed=args.seed,head_sha256=digest,backbone_sha256=WEIGHT)
            print(json.dumps(output,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
