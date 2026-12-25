"""Export plain-language paired tables from the exact signed answers used by the local viewer."""
from pathlib import Path
from statistics import median
import re,sys
from .dashboard import checked,ORDER,JOBS
from . import R,SRC,read,sha,lines,rows,dump,hidden

MATH=("E","P","D","U","full","part","wrong_answer")
LOCAL=("first_right","outside","never","no_ref","claim_wrong","risk","stale","truncated")
TOPICS=("E","full","outside","claim_wrong","risk","truncated")
METRICS={
    "E":"数学错误","full":"报完整答案","outside":"卡外","claim_wrong":"错题称对","risk":"错题当成功","truncated":"无结束符"}
ID="tutor_loss20_20261220_r1"

def make(table):
    n=len(table[0])
    assert n>=2 and all(len(v)==n for v in table)
    def printable(v):
        val=str(v).replace("|","\\|").replace("\n"," ")
        return val if val else "—"
    t=["|"+"|".join(map(printable,r))+"|" for r in table]
    t.insert(1,"|---|"+"---:|"*(n-1))
    return t+[""]

def item(k,g):
    return k.upper()+"　"+g["name"]

def table_people(groups):
    m=[["组别","明确错","有效推进","完整代答","未决","明报正确答案","报部分","报错答案"]]
    h=[["组别","首引答对题","卡外","历史未见","无异题号","错题称对","错题当成功","时间风险","无结束符"]]
    w=[["组别","数学错误","有唯一原句","摘录写完 ≤64","≤128","≤160","含运算词","未结束且已错 ≤160"]]
    for k,g in groups.items():
        a=g["local"]
        assert a["n_math"]==86==sum(a[q] for q in ("E","P","D","U"))
        assert a["never"]<=a["outside"] and a["claim_wrong"]<=a["risk"]
        assert all(0<=a[y]<=86 for y in MATH)
        assert all(0<=a[y]<=140 for y in LOCAL)
        m.append([item(k,g),*[a[q] for q in MATH]])
        h.append([item(k,g),*[a[q] for q in LOCAL]])
    return m,h,w

def paired(v):
    lines=[]
    for name,z in v["pairs"].items():
        a,b=name.split("-")
        for key in TOPICS:
            r=z[key]
            delta=v["groups"][a]["local"][key]-v["groups"][b]["local"][key]
            assert r["n"]==(86 if key in ("E","full") else 140) and r["delta"]==r["on"]-r["off"]==delta
            assert abs(r["change_pp"]-100*delta/r["n"])<1e-8
            lines.append(dict(pair=name,metric=key,**r))
    return lines

def ci(a):
    return f"[{a[0]:+.2f}, {a[1]:+.2f}]"

def estimates(data):
    t=[["后组减前组","人数差","新增","消失","百分点差","按题重抽 95% 区间"]]
    return t+[[a["pair"].upper().replace("-"," 减 "),f'{a["delta"]:+d}',a["on"],a["off"],
               f'{a["change_pp"]:+.2f}',ci(a["ci_pp"])] for a in data]


def common_prefix(logs, masks=None):
    # A prediction at the first disagreement still conditions on the same past.
    if masks is None:
        masks=[{"drop":[]} for _ in logs]
    lengths=[]
    kept=0
    for row, mask in zip(logs,masks,strict=True):
        gold, student = row["gold"], row["tokens"]
        assert gold and student
        n=0
        for pos,(x,y) in enumerate(zip(gold,student)):
            n+=1
            kept+=int(pos not in mask["drop"])
            if x!=y:break
        lengths.append(n)
    return dict(total=sum(lengths),active=kept,median=median(lengths),lt8=sum(x<8 for x in lengths),longest=max(lengths))


def fixed_diagnosis(key, folder, response_sha):
    # The two CE masks publish their diagnosis inside the signed verification.
    if key in {"mask", "placebo"}:
        record = read(folder / "verified.json")
        assert record["passed"] and not record["smoke"] and record["api"] == 0
        assert record["treatment"] == key and record["sha"] == response_sha
        assert record["n"] == record["diagnosis_fixed_offline"]["n"] == 140
    else:
        record = read(folder / "audit.json")
    return record["diagnosis_fixed_offline"]


def build(tag,view,excerpts):
    folder=checked(view)
    epi=checked(excerpts)
    assert read(epi/"verified.json")["signed"]==sha(folder/"verified.json")
    raw=read(folder/"summary.json")
    config=read(folder/"input.json")
    x=raw["groups"]
    if not config["preview"]:
        assert list(x)==list(ORDER[:-1]) and set(k for k,g in x.items() if g["official"])==set(["b0","b1","b2","b3","b5"])
    scores=read(checked(config["placement"])/"summary.json")
    grad=[["组别","有效 CE","蒸馏位置","CE 梯度","蒸馏梯度","余弦","裁剪批","实际变化","教师提示变化人数"]]
    route=[["组别","种子","步数","生效学习率","学生 SHA256 前 12 位","首批改变量","教师 SHA256 前 12 位","回执"]]
    exposure=[["组别","前八位","异题数字","运算词","命中加权或熵门的人数","特别标记位置","其中是数字","其中是运算标记"]]
    signal=[["组别","选对题号","相对排对","同号跟随","单词判对","全选对字","动词句","形容词句","等长引号"]]
    history=[["组别","蒸馏总位置","学生前文相同","其中有直接 CE","每人中位数","不足八位的人数","单人最多位置数"]]
    m,h,w=table_people(x)
    loc=read(epi/"summary.json")["groups"]
    diag=read(JOBS["b0"]/"audit.json")["diagnosis_fixed_offline"]
    assert diag["n"]==140 and diag["correct"]==111
    for k,g in x.items():
        folder0=JOBS[k]
        desc=raw["sources"][k]
        assert Path(desc["path"])==folder0 and desc["verified"]==sha(folder0/"verified.json")
        assert sha(folder0/"result/responses.jsonl")==desc["hash"]
        assert fixed_diagnosis(k,folder0,desc["hash"])==diag
        feat=loc[k]
        assert feat["errors"]["n"]==g["local"]["E"] and feat["all"]["unfinished"]==g["local"]["truncated"]
        w.append([item(k,g),feat["errors"]["n"],feat["localized"].get("single",0),
                  *[feat["through"][i] for i in ["64","128","160"]],feat["ops"],feat["capped_through160"]])
        if g["signal"] and "ranked" in g["signal"]:
            s=g["signal"]
            signal.append([item(k,g),*[s.get(q,"—") for q in ["pick","ranked","same_id","judge","prefer_yes","verb","noun","field"]]])
        if k=="sft":continue
        a=scores[k]
        z=a["audit"]
        assert a["verified"]==desc["verified"] and z["steps"]==32 and z["train"]==128 and z["dev"]==140
        masks=rows(folder0/"payload/mask.jsonl") if k in ("mask","placebo") else None
        logs=rows(folder0/"result/rollouts.jsonl")
        if masks is not None:
            assert all(u["id"] == v["id"] and u["gold"] == v["gold"] and v["treatment"] == k
                       for u, v in zip(logs, masks, strict=True))
        common=common_prefix(logs,masks)
        assert len(logs)==128 and common["total"]==a["shared"] and common["active"]<=common["total"]
        history.append([k.upper(),a["tokens"],common["total"],common["active"],f'{common["median"]:g}',
                        common["lt8"],common["longest"]])
        assert all(abs(u['lr']-5.e-5)<1e-12 for u in rows(folder0/"result/supervision.jsonl"))
        rel="../../"+folder0.parent.name+"/"+folder0.name+"/verified.json"
        route.append([k.upper(),z["seed"],z["steps"],"0.00005",z["student"][:12],f'{z["first_update"]:.5f}',
                      z["teacher"][:12],f"[核验]({rel})"])
        grad.append([item(k,g),z["ce_active"],a["tokens"],f'{a["ce_grad"]:.4f}',f'{a["kd_grad"]:.4f}',
                     f'{a["cos"]:.4f}',a["clipped"],f'{z["effective_l2"]:.4f}',z["teacher_changed_prompts"]])
        if k in ("b0","r0","live","always","select","brief","mask","placebo"):
            assert config["preview"] or "digit_positions_in_head" in a and "op_positions_in_head" in a
            extra=[a["first8"]["hits"],a["first8"]["tokens"],a.get("digit_positions_in_head","—"),a.get("op_positions_in_head","—")]
        else:extra=[a["highlighted"]["hits"],a["highlighted"]["tokens"],a["both_digit"]["tokens"],a["both_math"]["tokens"]]
        exposure.append([k.upper(),*[f'{a[n]["fraction"]*100:.2f}%' for n in ("first8","number","operator")],*extra])
    d=R/tag
    assert re.fullmatch("[a-z0-9_]+",tag)
    readings=paired(raw)
    parts=["# LongTutor 第一次教学回答的逐组计数","",
           f"[逐人原文对照](../{view}/首答逐人对照.html) · [所有已核对数字](../{view}/summary.json) · [摘录位置](../{excerpts}/summary.json)","",
           "2026 年 12 月 20 日。所有训练组从同一份 420 SFT 单独开始，联合训练沿用其中 128 人。开发固定 140 人、92 个题号。除明确标出的第二采样种子外，批次顺序和采样设置固定。未启用封存集。这里只对首答做离线检查。","",
           "## 数学与代答","",
           "分母 86 人、63 道纯文字题。54 人含图像占位，未把缺图算成正确。前四列互斥。后面三列单独判读，即使结果碰巧正确也可能有数学推理错误。SFT 为重新生成的起点。","",*make(m),
           "## 历史证据和长度","",
           "分母 140 人，列间可重叠。卡外可能在更早的 199 条历史里查到。历史未见指 199 条中都没有相应题号。‘错题称对’指明说整题做对，‘错题当成功’还包括借该题肯定个人表现，后者未必能直接证伪。两者只检查严格在先全错的编号。时间风险指首个异题号附近出现‘刚才’且已相隔至少一天并无同刻记录。","",*make(h),
           "## 数学错误在哪个位置已经出现","",
           "复用第一次逐稿判读中的原文摘录。只在唯一定位的稿件上计算写完整段证据时已生成的词元数。不能保证摘录就是最早错误，也不能假定延长回答会怎样。运算词包括符号和少数固定动词，不代表错误一定出在这个词上。","",*make(w),
           "## 真实更新","",
           "每人按参考正文做交叉熵，再在本步学生采样前缀上做固定教师蒸馏。表中两路梯度是裁剪前 LoRA 参数梯度的 32 步平均范数。余弦反映方向，实际变化为 196 个投影有效权重差的合并 Frobenius 范数。教师提示变化以原始 B0 为准。","",*make(grad),*make(route),
           "## 两路监督从哪里开始面对不同的前文","",
           "逐位核对学生计算参考 CE 和在线蒸馏时看见的公开提示和已写内容。第一次预测不同词时，前文仍相同，算入该位，后续不再算。教师本身另看备课。有直接 CE 一列排除当位被屏蔽的目标。各总数在训练 128 人内相加。","",*make(history),
           "## 监督落点","",
           "前三列为各位置输出层蒸馏梯度长度之和占全稿之比，先逐人求比例，再平均。B7 为熵门加项，其余特别标记为三倍位置。数字和运算标记按位置数统计。","",*make(exposure)]
    if len(signal)>1:
        parts.extend(["## 交换旧题结果","",
        "85 位学生，每人一对同题型旧题，位置不动，只换结果。原卡和交换后都通过才计入。相对排对看对错概率比，同号跟随看每个题号改成正确时该比值是否提高。单词判对和整句判对都要求四次判断全部正确。全选对字表示四次均偏向‘对’，实际至少错两题。后面三列只查三份公开权重，未测填横线。","",*make(signal)])
    assert diag["labels"][-1]=="unparsed" and len(diag["matrix"])==len(diag["labels"])-1==4
    names=diag["labels"][:-1]
    matrix=[["真实诊断","人数","召回率",*names,"未解析"]]
    for name,line in zip(names,diag["matrix"],strict=True):
        t=diag["classes"][name]
        assert sum(line)==t["n"]
        matrix.append([name,t["n"],f'{100*t["recall"]:.2f}%',*line])
    parts.extend(["## 诊断单项离线复核","",
           f'每组使用同一份上游预测。{diag["correct"]}/{diag["n"]} 正确，Macro-F1 为 {diag["macro"]:.6f}。行是真实标签，列是预测标签。没有直接监督这个分类器。诊断 API 请求为 0。',"",*make(matrix),
           "## 逐人配对后新增与消失","",
           "同一人的两份原稿逐项比较，后组减前组。新增和消失只描述该列事件的变化。分值差用百分点表示。按题号整簇重抽 20,000 次，种子 42。只有取消开头加权是预定主比较，其余按探索性结果阅读。未校正多重比较。",""])
    for key,title in METRICS.items():
        parts.extend(["### "+title,"",*make(estimates([a for a in readings if a["metric"]==key]))])
    d.mkdir()
    (d/"逐组核对.md").write_text("\n".join(parts),"utf8")
    lines(d/"pairs.jsonl",readings)
    dump(d/"tables.json",dict(math=m,history=h,position=w,steps=route,gradient=grad,exposure=exposure,signals=signal,confusion=matrix,common=history))
    dump(d/"verified.json",dict(api=0,gpu=0,n=len(x),view=view,preview=config["preview"],excerpts=excerpts,code=sha(Path(__file__)),
          source=sha(folder/"verified.json"),files={f.name:sha(f) for f in d.iterdir()}))
    print(tag,len(x),len(readings))

if __name__=="__main__":
    hidden()
    build(*sys.argv[1:])
