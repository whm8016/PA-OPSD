"""Public-only prompts used verbatim for the student and deployment."""
import json
import re
from pathlib import Path
from scripts.experiments.study_cards import bridge_opd as b
from scripts.experiments.study_cards.evidence_policy import split, qid
from scripts.experiments.study_cards.relation_write import STRATEGY, text
from scripts.experiments.study_cards.content_opsd import ids

ROOT=Path('../relation_opd_20261214_r1')
BASE=Path.home()/'opsd-bupt/models/qwen2.5-7b-instruct-a09a354'
SELECT='112b53c1756978e9f2421bbc03e4dde9b799c26daf02b83998829b53619464b4'
def prompt(now,old,diagnosis,system,count=None):
    if old:
        info='学生之前答对的旧题\n'+old
        task=('第一句用“还记得”唤起答对旧题中的具体数量或条件。第二句说清能借用的数学关系和这次要调整的地方。'
              '不能把旧题的数值搬到本题，不猜学生用过的解法。')
    else:
        info='没有足够相关的答对旧题。'
        if count is not None:
            info+=f'历史中知识点有交集的练习共{count[0]}次，其中正确{count[1]}次。'
            task='用一句准确的练习统计鼓励孩子，不能说以前做过哪道具体题，随后专注本题。'
        else:task='直接从本题起步，绝不提以往。'
    user=f'当前错题\n{now}\n{info}\n教学方法：{STRATEGY[diagnosis]}\n{task}像在孩子身边讲题，给出一个带具体量的中间关系或画图动作，最后只问一个能接着做的小问题。图略时不编图中信息。不说诊断和题号，不直接给答案。只写约120字反馈。'
    return [system,dict(role='user',content=user)]
def public(r,k):
    c,h=split(r)
    stats=json.loads(r['public'][1]['content'].split('学情记录\n')[1].split('\n预测诊断：')[0])
    count=(stats['相关作答数'],stats['正确数'])
    return prompt(text(c),text(h[k]) if k else '',r['prediction'],r['public'][0],count if count[0] else None)
def devset():
    path=ROOT/'packet'
    assert b.data.digest(path/'dev.jsonl')==b.DEV
    f=ROOT/'smooth_42/student.jsonl'
    assert b.data.digest(f)==SELECT
    scores={r['pair']:r['score'] for r in b.data.read_jsonl(f)}
    assert len(scores)==173
    result=[]
    for r in b.packet_rows(path,'dev'):
        c,h=split(r)
        score,k=max(((scores[f'[{qid(c)}]-[{i}]'],i) for i in h),default=(0,None))
        k=k if score>=.5 else None
        result.append(dict(id=r['id'],prediction=r['prediction'],selected=k,chat=public(r,k)))
    assert len(result)==140
    return result
def generate(m,tok,rows,out):
    import torch
    m.eval()
    with out.open('x',encoding='utf8') as f,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(rows),8):
            batch=rows[i:i+8]
            pp=[ids(tok,r['chat']) for r in batch]
            for r,p,s in zip(batch,pp,b.generate(m,pp,tok),strict=True):
                print(json.dumps(dict(**r,prompt=p,tokens=s,content=tok.decode(s,skip_special_tokens=True)),ensure_ascii=False),file=f)
            f.flush()
            print(out,i+len(batch),flush=True)
def init():
    from transformers import AutoTokenizer
    import torch
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    rev=b.op.verified_base(ROOT/'pin',BASE)['base_revision']
    assert rev=='a09a35458c702b33eeacc393d103063234e8bc28'
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    m=b.op.baseline.new_student(BASE)
    reduce_mlp_peak(m,training_only=True)
    for layer in m.modules():
        if isinstance(layer,torch.nn.Dropout):layer.p=0
    m.eval()
    assert not any(x['frobenius'] for x in b.op.baseline.update_norms(m).values())
    return m,tok,rev
if __name__=='__main__':
    import time
    out=Path('base');out.mkdir()
    rows=devset()
    m,tok,rev=init()
    b.data.write_json(out/'config.json',dict(selector=SELECT,base=rev,dev=b.DEV,limit=192,code=b.data.digest(Path(__file__))))
    pilot=[r for v in [True,False] for r in [r for r in rows if bool(r['selected'])==v][:2]]
    assert len(pilot)==4
    generate(m,tok,pilot,out/'pilot.jsonl')
    for i in range(1200):
        if Path('base.go').exists():break
        time.sleep(1)
    else:raise TimeoutError()
    (out/'generate').mkdir()
    generate(m,tok,rows,out/'generate/responses.jsonl')
