"""Deployment inputs. No reference, no annotation and no problem bank."""
import copy
import re

SYS = "你是小学数学教研员。只依据题面给授课老师一条简短的数学提示。"
ASK = "写清题中数量或几何关系，再指出可让学生自己做的第一步。核对运算方向、单位与约束。不计算最终答案，不给选项，不谈学生，不编号。若缺图，只说从题面能确定的通用判别方法。用中文，限80字。"
TAIL = "\n请先核对数学关系，再结合学情按指定策略给学生一个可执行的下一步。不要提及备课，也不要直接给最终答案。"

def split(x):
    assert set(x)=={"id","prediction","public"}
    m=x["public"][1]["content"]
    title,number,body=m.split("\n",2)
    assert title=="当前题" and re.fullmatch(r"\[\d+\]",number)
    body, _ = body.split("\n时间:",1)
    assert "\n知识点:" in body and not any(t in body for t in ("学情记录","结果:","预测诊断","教学策略","<|"))
    return number[1:-1],body

def unique(rows):
    questions={}
    for r in rows:
        k,body=split(r)
        if questions.setdefault(k,body)!=body:
            raise ValueError("inconsistent question")
    return [dict(id=k,prediction=None,public=[dict(role="system",content=SYS),
        dict(role="user",content=body+"\n"+ASK)]) for k,body in questions.items()]

def augment(row,notes):
    q,_=split(row)
    note="无" if notes is None else notes[q]
    if "<|" in note:
        raise ValueError("control sequence in note")
    result=copy.deepcopy(row)
    result["public"][1]["content"]+="\n备课提示（可能有误，以本题为准）\n"+note+TAIL
    return result
