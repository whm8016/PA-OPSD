"""Action prompts. Gold codes are not consulted to render either the student or the teacher."""
import hashlib,json
from pathlib import Path
from tokenizers import Tokenizer
from .io import rows,use,lines,sha,write
from . import DIR

TOKEN=Path('data/models/qwen2.5-7b-instruct-a09a354/tokenizer.json')
SYSTEM="""你是小学数学备课助手。判断应引导学生先列哪类关系式，再核查两条旧练习是否可用。只输出三个连续的半角数字。
首位判断当前错题的核心等量关系。
1 两量相加求总量，包含利用和求份数。
2 两量相减求差量，包含相差、一样多或变化后相等。
3 用两种分配方案分别表示同一总量，比较盈亏。
第二、三位分别判断旧题甲、乙。先独立判断旧题属于上述哪类，再与当前类别比较。只比较核心关系，不要求所求对象或数值相同。
0 类别不同，不引用。
1 同类且该题答对，可以回顾。
2 同类但该题答错，只能提示需要核对。
不得从旧题正误断言学生已掌握或必然不会。不输出解释。"""
def public(x,rev):
    ix=[1,0] if rev else [0,1]
    past=['旧题'+k+'（当时答'+('对' if x['correct'][j] else '错')+'）：'+x['text'][j+1] for k,j in zip('甲乙',ix)]
    return '\n'.join(['当前错题：'+x['text'][0]]+past)

def advice(x,rev,swap):
    a,b=x['eq'][1:]
    if bool(rev)!=bool(swap):a,b=b,a
    return '\n核过的列式（各题变量独立）\n当前 '+x['eq'][0]+'\n甲 '+a+'\n乙 '+b

def chat(x,rev,kind,experience=''):
    assert kind in ('public','teacher','swap')
    if kind=='public':assert not experience
    prompt=public(x,rev)
    if kind!='public':prompt+=advice(x,rev,kind=='swap')+experience
    return [dict(role='system',content=SYSTEM),dict(role='user',content=prompt+'\n依次给出当前关系、甲的用途、乙的用途。只写三位数字。')]

def render(tok,x,rev,kind,experience=''):
    raw=chat(x,rev,kind,experience)
    t=''.join('<|im_start|>'+r['role']+'\n'+r['content']+'<|im_end|>\n' for r in raw)+'<|im_start|>assistant\n'
    ids=tok.encode(t,add_special_tokens=False).ids
    assert len(ids)<1024 and tok.decode(ids,skip_special_tokens=False)==t
    return ids

def run(out,source):
    tok=Tokenizer.from_file(str(TOKEN))
    checked=rows(use(source,'samples.jsonl'))
    selected=[x for x in checked if x['part']=='pilot']
    assert len(selected)==123 and tok.encode('0123').ids==[15,16,17,18]
    tasks=[]
    for x in selected:
        for rev in (False,True):
            for k in ('public','teacher','swap'):
                ids=render(tok,x,rev,k)
                tasks.append(dict(i=x['i'],order=int(rev),arm=k,chat=chat(x,rev,k),ids=ids))
    lines(out/'samples.jsonl',tasks)
    cfg=dict(source=source,sha=sha(use(source,'samples.jsonl')),prompts=sha(DIR/'prompts.py'),n=len(tasks),
        actual=len(selected),pilot=24,maxlen=max(len(x['ids']) for x in tasks),tokenizer=sha(TOKEN),api=0)
    write(out/'checks.json',cfg);print(cfg)
