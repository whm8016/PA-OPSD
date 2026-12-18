"""Prompt revision after screening the ambiguous equation-only teacher on pilot learners."""
from .prompts import public,TOKEN,Tokenizer,SYSTEM,rows,use,lines,sha,write,DIR
from .panel import KINDS
LABELS={'S':'总量相加','D':'两量求差','allocation':'两种分配'}
RULES=SYSTEM+"""
示例（只演示格式）
当前为总量相加，甲同类答对，乙不同类，输出110
当前为两量求差，甲不同类，乙同类答错，输出202
当前为两种分配，甲同类答错，乙同类答对，输出321"""
def annotated(panel):
    groups={x['q']:x['operation'] for x in rows(use(panel,'math.jsonl'))}
    return [dict(x,rel=[groups[q] for q in x['qs']]) for x in rows(use(panel,'samples.jsonl'))]

def advice(x,rev,swap,level='full'):
    assert level in ('full','names','eq','text')
    ix=[1,0] if rev else [0,1]
    ans=['','经过核对的数学分析（各题变量独立）']
    c=x['rel'][0]
    def portion(j):
        return ('关系为'+LABELS[x['rel'][j]] if level!='eq' else '')+('，列式 '+x['eq'][j] if level!='text' else '')
    ans.append('当前'+portion(0))
    for name,j in zip('甲乙',ix):
        k=1+(1-j if swap else j)
        info='旧题'+name+portion(k)
        if level in ('full','text'):
            info+='。与当前'+('同类' if x['rel'][k]==c else '不同类')+'，当时答'+('对' if x['correct'][j] else '错')
        ans.append(info)
    return '\n'.join(ans)

def chat(x,rev,kind,experience='',level='full'):
    assert kind in ('public','teacher','swap')
    if kind=='public':assert not experience
    prompt=public(x,rev)
    if kind!='public':
        prompt+=advice(x,rev,kind=='swap',level)+experience
    return [dict(role='system',content=RULES),dict(role='user',content=prompt+'\n依次给出当前关系、甲的用途、乙的用途。只写三位数字。')]

def render(tok,x,rev,kind,experience='',level='full'):
    raw=chat(x,rev,kind,experience,level)
    t=''.join('<|im_start|>'+r['role']+'\n'+r['content']+'<|im_end|>\n' for r in raw)+'<|im_start|>assistant\n'
    ids=tok.encode(t,add_special_tokens=False).ids
    assert len(ids)<1024 and tok.decode(ids,skip_special_tokens=False)==t
    return dict(i=x['i'],order=int(rev),arm=kind,chat=raw,ids=ids)

def run(out,source,level='full'):
    tok=Tokenizer.from_file(str(TOKEN))
    selected=[x for x in annotated(source) if x['part']=='pilot']
    assert len(selected)==123
    tasks=[render(tok,x,rev,k,level=level) for x in selected for rev in (False,True) for k in ('public','teacher','swap')]
    lines(out/'samples.jsonl',tasks)
    cfg=dict(source=source,sha=sha(use(source,'samples.jsonl')),prompts=sha(DIR/'coach.py'),n=len(tasks),
        actual=len(selected),pilot=24,maxlen=max(len(x['ids']) for x in tasks),tokenizer=sha(TOKEN),level=level,api=0)
    write(out/'checks.json',cfg);print(cfg)
