"""Run one frozen writer, changing only the output of a public relation selector."""
import json,re,time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from . import bridge_opd as b
from .evidence_policy import qid,split
from .content_opsd import ids
from .relation_opd import PIN

STRATEGY={
    'Recall Failure':'唤起记忆。用一个具体线索帮助孩子回想关键规则，再问怎样用它处理眼前条件。',
    'Procedural Error':'分步搭脚手架。把最容易弄混的一步拆成两个小动作，写出有具体数字或符号的中间关系，留一步请孩子做。',
    'Conceptual Gap':'讲清概念。用孩子听懂的话解释为什么这样做，给一个非常短的小例子，再问回本题。',
    'Transfer Deficit':'类比迁移。先说不变的数学关系，再点明条件哪里变了，问第一步怎么调整。没有可用旧题时用本题的简化例子。'
}
def text(x):
    return re.sub(r'question_\d+-image_\d+', '（图略）',x.split('\n时间:')[0].split('\n',1)[1])
def make(r,s):
    c,h=split(r)
    q=qid(c)
    score,k=max(((s[f'[{q}]-[{i}]'],i) for i in h),default=(0,None))
    k=k if score>=.5 else None
    card=json.loads(r['public'][1]['content'].split('学情记录\n')[1].split('\n预测诊断：')[0])
    a=card['正确数']
    if k:
        topic=h[k].split('知识点: ')[1].splitlines()[0].split(', ')[-1]
        lead=f'还记得你之前做对的[{k}]题吗？那道题练的是“{topic}”。这一次，'
        task=f'旧题练习主题是“{topic}”。如适合，可用这一思路启发孩子。只讲本题的条件和解题步骤，不猜测以往解法和题目细节。'
    else:
        lead=(f'之前和这道题有知识点重合的练习中，你有{a}次答对的记录。' if a else '')+'先'
        task='没有可用的类比旧题。专注眼前题目，不再叙述过往。'
    u=f'当前错题\n{text(c)}\n{task}\n教学方法：{STRATEGY[r["prediction"]]}\n像老师坐在孩子身边一样，具体讲清依据，再给出能写在纸上的数学第一步。最后只留一个小问题让孩子接着做。没看到图就请孩子在原图操作，不编图中信息。不报答案，不提诊断。约140个字。'
    return k,lead,[r['public'][0],dict(role='user',content=u)]
def run():
    out=Path('write2');out.mkdir()
    dev=b.packet_rows(Path('packet'),'dev')
    assert b.data.digest(Path('packet/dev.jsonl'))==b.DEV
    assert b.data.digest(Path('bundle.json'))==PIN
    path=Path.home()/'opsd-bupt/models/qwen2.5-7b-instruct-a09a354'
    revision=b.op.verified_base(Path('pin'),path)['base_revision']
    adapter=Path('../bridge_opd_20261213_r3/repeat/adapter')
    key=b.data.digest(adapter/'adapter_model.safetensors')
    assert key=='ec2de894be4b642b6afef3bea5928c6d6426249ec1ccf5bb9a7fe9a8d9ecd549'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=b.op.baseline.new_student(path)
    model.load_adapter(adapter,adapter_name='writer')
    model.set_adapter('writer');model.eval()
    cache={}
    for arm in ['cross_42','plain_42']:
        d=Path(arm)
        conf=b.data.read_json(d/'config.json')
        rec=b.data.read_json(d/'receipt.json')
        assert conf['bundle']==PIN and rec['steps']==75 and rec['reload']
        src=d/'student.jsonl'
        sc={x['pair']:x['score'] for x in b.data.read_jsonl(src)}
        assert len(sc)==173
        b.data.write_json(out/(arm+'.json'),dict(writer=key,base=revision,selector=rec['sha'],scores=b.data.digest(src),dev=b.DEV,code=b.data.digest(Path(__file__)),limit=192,batch=8,greedy=True))
        plans=[]
        for r in dev:
            k,lead,chat=make(r,sc)
            p=ids(tok,chat)+tok.encode(lead,add_special_tokens=False)
            plans.append(dict(id=r['id'],prediction=r['prediction'],selected=k,lead=lead,chat=chat,prompt=p))
        def generate(rows,name):
            with (out/(name+'.jsonl')).open('x',encoding='utf8') as f,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for i in range(0,len(rows),8):
                    batch=rows[i:i+8]
                    missing=[p['prompt'] for p in batch if tuple(p['prompt']) not in cache]
                    if missing:
                        seqs=b.generate(model,missing,tok)
                        for p,seq in zip(missing,seqs,strict=True):cache[tuple(p)]=seq
                    for p in batch:
                        t=cache[tuple(p['prompt'])]
                        assert p['prompt']==ids(tok,p['chat'])+tok.encode(p['lead'],add_special_tokens=False)
                        content=p['lead']+tok.decode(t,skip_special_tokens=True)
                        assert content==tok.decode(tok.encode(p['lead'],add_special_tokens=False)+t,skip_special_tokens=True)
                        print(json.dumps(dict(**p,tokens=t,content=content),ensure_ascii=False),file=f)
                    f.flush()
                    print(name,i+len(batch),len(cache),flush=True)
        if arm=='cross_42':
            sample=[r for val in [True,False] for r in [x for x in plans if bool(x['selected'])==val][:2]]
            assert len(sample)==4
            generate(sample,'pilot');cache.clear()
            for _ in range(1500):
                if (out/'approved').exists():break
                time.sleep(1)
            else:raise TimeoutError('pilot')
        generate(plans,arm)
if __name__=='__main__':run()
