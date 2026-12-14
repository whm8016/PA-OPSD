"""Locate a student's first arithmetic conflict; optionally consult a trained head on unknown steps."""
import argparse
import json
from pathlib import Path

from .arithmetic_check import ArithmeticCheck, value


def locate(question,steps,unknown=None,route_by_question=False):
    if not isinstance(question,str) or not question.strip():
        raise ValueError("question must contain text")
    if not isinstance(steps,list) or not steps or any(not isinstance(s,str) or "\n" in s or "\r" in s for s in steps):
        raise ValueError("steps must be a nonempty list of single-line strings")
    use_arithmetic=not route_by_question or value(question.strip().removesuffix("="),{}) is not None
    verifier=ArithmeticCheck(question) if use_arithmetic else None
    if route_by_question and use_arithmetic:
        unknown=None
    decisions=[]
    for i,step in enumerate(steps,1):
        state=verifier.step(step) if verifier is not None else dict(status="unknown",checks=[])
        if verifier is None and unknown is None:
            raise ValueError("the neural route requires a scoring model")
        stop=state["status"]=="conflict"
        if state["status"]=="unknown" and unknown is not None:
            p,t=unknown(question,steps[:i])
            state.update(continue_probability=p,threshold=t)
            stop=p<t
        decisions.append(state)
        if stop:
            return dict(first_error=i,step_text=step,observed_steps=i,evidence=decisions)
    return dict(first_error=0,step_text=None,observed_steps=len(steps),evidence=decisions)


def neural_fallback(seed):
    import torch
    from torch.nn import functional as F
    from .human_step_features import Reader,sha
    from .predict_first_error import ROOT,read_json
    run=ROOT/"outputs/math_tutor_opd/rank_stop_20261213_r1"
    lockpath=run/"frozen/lock.json"
    if read_json(run/"scores/receipt.json")["lock"]!=sha(lockpath):
        raise ValueError("thresholds do not match the scored run")
    lock=read_json(lockpath)
    weight=run/f"seed_{seed}/formal/online.pt"
    if sha(weight)!=lock["weights"][str(seed)]["online"]:
        raise ValueError("unexpected trajectory head")
    head=torch.load(weight,weights_only=True,map_location="cpu")
    threshold=lock["thresholds"]["online"]["t"]
    reader=None
    torch.set_num_threads(4)
    @torch.inference_mode()
    def check(question,prefix):
        nonlocal reader
        if reader is None:
            reader=Reader(ROOT/".codex_tmp/skywork_prm_719b56b")
        h,z,_=reader.steps(question,prefix)
        score=z[-1]+F.linear(F.normalize(h[-1:],dim=1),head["weight"],head["bias"]).flatten()[-1]
        return float(score.double().sigmoid()),threshold
    return check


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--mode",choices=("check","hybrid","routed"),default="check")
    parser.add_argument("--seed",type=int,choices=(20261212,20261213,20261214),default=20261212)
    args=parser.parse_args()
    fallback=neural_fallback(args.seed) if args.mode in ("hybrid","routed") else None
    with args.input.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():continue
            row=json.loads(line)
            if not isinstance(row,dict) or not {"question","steps"}<=row.keys() or row.keys()-{"id","question","steps"}:
                raise ValueError("expected question and steps with optional id")
            result=locate(row["question"],row["steps"],fallback,route_by_question=args.mode=="routed")
            print(json.dumps(dict(id=row.get("id"),mode=args.mode,**result),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
