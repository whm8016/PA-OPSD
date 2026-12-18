"""Single-item diagnosis audit. The router is unchanged, no diagnosis tokens are generated here."""
from .ship import pin
from ...tutor_repair.task import rows,add,write

LABELS=["Conceptual Gap","Procedural Error","Recall Failure","Transfer Deficit"]
def reference():
    gold={}
    for batch in ("pilot","rest"):
        for x in rows(pin("verify_quote_"+batch+"01","router.jsonl")):
            i=x["i"]
            if i in gold:assert gold[i]==x
            gold[i]=x
    assert len(gold)==58
    return gold

def diagnostics(gold,pred):
    assert gold.keys()==pred.keys()
    mat=[[0]*5 for _ in range(4)]
    for i,y in gold.items():
        mat[LABELS.index(y)][LABELS.index(pred[i]) if pred[i] in LABELS else 4]+=1
    classes={}
    for i,label in enumerate(LABELS):
        n=sum(mat[i]);calls=sum(r[i] for r in mat);tp=mat[i][i]
        classes[label]=dict(n=n,predicted=calls,tp=tp,recall=tp/n if n else None,
                         f1=2*tp/(n+calls) if n+calls else 0)
    acc=sum(v["tp"] for v in classes.values())
    return dict(n=len(gold),correct=acc,accuracy=acc/len(gold),macro_f1=sum(v["f1"] for v in classes.values())/4,
                classes=classes,confusion=mat,rows=LABELS,cols=LABELS+["blank/other"],api=0,
                note="诊断单项离线复核。沿用固定输入预测。缺类 F1 置零，零支持召回无定义。")

def verify_fixed(out,all_predictions):
    frozen=reference()
    records={}
    for t in all_predictions:
        g=frozen[t["i"]]
        assert g["q"]==t["q"] and g["prediction"]==t["prediction"]
        records[t["i"]]=g
    for i in sorted(records):
        add(out/"router.jsonl",records[i])
    report=diagnostics({i:t["gold"] for i,t in records.items()},{i:t["prediction"] for i,t in records.items()})
    write(out/"diagnosis.json",report)
    return report
