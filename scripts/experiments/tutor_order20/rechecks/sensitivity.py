"""Descriptive subgroup checks to separate selection, numerical cues and card order."""
import argparse
from datetime import datetime
from pathlib import Path
from .report import D, O, read, rows, sha, save, report


def run(job):
    initial = O/"review01"
    known = read(initial/"verified.json")
    assert known["passed"] and known["source"] == sha(Path(__file__).with_name("report.py"))
    assert sha(D/"observed02/labels.jsonl") == read(D/"observed02/frozen.json")["labels"]
    assert all(sha(initial/file)==digest for file,digest in known["files"].items())
    group = rows(initial/"people.jsonl")
    labels = rows(D/"observed02/labels.jsonl")
    for x,label in zip(group,labels,strict=True):
        assert x["ordinal"] == label["index"]+1 and x["q"]==label["q"] and x["marker"]==label["anchor"]
        x["strict_math"] = bool(label["strict"]) and label["label"] in ("right","wrong")
        rank=x["rank"]
        x["near_relation"] = rank["ranks"].get(rank["near"],{}).get("kind")
        x["other_relation"] = rank["ranks"].get(rank["other"],{}).get("kind")
    choices = [x for x in group if x["rank"]["near"]!=x["rank"]["other"]]
    known = [x for x in choices if x["near_relation"]!="fallback"]
    wrong = [x for x in group if x["scope"]=="visible_wrong"]
    subsets = {
        "all": group, "actual_choice": choices, "reviewed_choice": known,
        "reviewed_vs_fallback":[x for x in known if x["other_relation"]=="fallback"],
        "fallback_vs_fallback":[x for x in choices if x["near_relation"]=="fallback"],
        "strict_only":[x for x in group if x["strict_math"]],
        "strict_wrong":[x for x in group if x["strict_math"] and x["label"]=="wrong"],
        "strict_right":[x for x in group if x["strict_math"] and x["label"]=="right"],
        "W_related":[x for x in group if x["lost_related"]["W"]],
        "Wm_related":[x for x in group if x["lost_related"]["Wm"]],
        "first_wrong":wrong, "first_wrong_removed":[x for x in wrong if x["first"] in x["removed"]["Wm"]],
        "first_wrong_stays":[x for x in wrong if x["first"] not in x["removed"]["Wm"]]}
    assert [len(z) for z in subsets.values()]==[128,56,17,11,39,92,20,72,19,17,15,11,4]
    result={}
    for label,members in subsets.items():
        info={"ordinals":[x["ordinal"] for x in members],
              "strict_count":sum(x["strict_math"] for x in members)}
        for a,b,t in (("select","other","d"),("math","neutral","d"),
                      ("select","joint","average"),("W","joint","average"),("Wm","Rm","average")):
            pair={}
            for k in ["digit","math_margin","math_win","observed_signed","strict_signed"]:
                field="observed_signed" if k=="strict_signed" else k
                pair[k]=report(members,lambda x: (x[t][a][field]-x[t][b][field])
                               if k!="strict_signed" or x["strict_math"] else 0.)
            if label.startswith("first_wrong"):
                for tag in (["forward","reverse","average","interaction"] if t=="average" else ["d"]):
                    pair[tag+"_branch"]=report(members,lambda x: x[tag][a]["first_off_allowed"]-x[tag][b]["first_off_allowed"])
            info[a+"_vs_"+b]=pair
        result[label]=info
    save(job/"details.json",result)
    save(job/"verified.json",{
        "date":datetime.now().astimezone().isoformat(),"source":sha(Path(__file__)),
        "inputs":sha(initial/"people.jsonl"),"labels":sha(D/"observed02/labels.jsonl"),
        "report":sha(job/"details.json"),"api":0,"gpu":0,"passed":True,
        "notes":"Post hoc checks of locked D labels. Non-strict labels contribute zero to strict_signed. "
                "D selects between successful items in original order only. P/O effects averaged by person.",
        "groups":{k:len(v) for k,v in subsets.items()}})
    print(read(job/"verified.json")["groups"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    name=parser.parse_args().name
    assert __debug__ and name.startswith("sensitivity") and name.isalnum()
    dest=O/name
    dest.mkdir(exist_ok=False)
    with (dest/"status.log").open("x", encoding="utf8") as f:
        print(datetime.now().astimezone().isoformat(),"start", file=f)
        try:
            run(dest)
        except BaseException as err:
            print(datetime.now().astimezone().isoformat(),"failed", repr(err),file=f)
            raise
        print(datetime.now().astimezone().isoformat(),"pass", file=f)
