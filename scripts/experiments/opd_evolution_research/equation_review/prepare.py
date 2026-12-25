"""Separate public and teacher material. Exact prompt IDs, no guesses by token length."""
from .common import *
from tokenizers import Tokenizer
from functools import lru_cache

SYS='你是小学数学导师。先独立备课再复核。每次只写一行以 x 为未知量的完整方程，体现题目中的数量关系。不解方程，不写 x 的值，不输出其他文字。用半角数字、x、+、-、*、/、括号和等号。'
REQ='请逐项核对你刚才的草稿。对照原题检查各个量的含义、变化前后和单位，保留正确列式，改正错误。只输出你将向学生展示的一行完整方程，不解方程。'
def encode(tok,s):return tok.encode(s,add_special_tokens=False).ids
def prompt(tok,msg):
    t=''.join('<|im_start|>'+r['role']+'\n'+r['content']+'<|im_end|>\n' for r in msg)+'<|im_start|>assistant\n'
    ids=encode(tok,t)
    assert tok.decode(ids,skip_special_tokens=False)==t
    return ids

def visible(c,r):
    stats=('此前记录中，异题簇首答共%d次，答对%d次。'%(c['prior_n'],c['prior_correct'])) if c['prior_n'] else '此前没有可用的异题簇首答。'
    return '这名学生本题答错。'+stats+'没有学生的解题过程。\n本题：'+r['body']+'\n请设'+r['role']+'为 x，列出方程草稿。'

def private(x):
    m,b,n,c,t=x['coefficients']
    def show(a,d):
        if a==0:return str(d)
        coef='x' if a==1 else '-x' if a==-1 else str(a)+'x'
        return coef+(f'{d:+}' if d else '')
    first=show(m,b);second=show(n,c)
    rel={'S':f'两部分的和为{t}','D':f'第一部分减去第二部分得到{t}',
          'E':'两部分表示同一个量','V':f'这一部分的值为{t}'}[x['kind']]
    desc='第一部分为'+first+'。'
    if x['kind']!='V':desc+='第二部分为'+second+'。'
    return {'W':f'可用 x 取 {x["base"]} 代回检查等式。请按题意列式，勿给出答案。',
        'M':desc+rel+'。请按题意列式，勿给出答案。',
        'N':'仔细阅读条件并检查等式是否合理。请按题意列式，勿给出答案。'}

def render(tok,c,r,t,include_truth=True):
    assert r['q']==c['q'] and r['verified']
    problem=visible(c,r)
    def msgs(s):return [dict(role='system',content=SYS),dict(role='user',content=problem+s)]
    head={'P':prompt(tok,msgs(''))}
    extra={}
    if include_truth:
        extras=private(t)
        budget=max(len(encode(tok,'\n仅供备课：'+v)) for v in extras.values())
        for k,text in extras.items():
            prefix='\n仅供备课：'+text
            n=budget-len(encode(tok,prefix))
            assert n>=0,(c['q'],prefix,n)
            extra[k]=prefix+'◇'*n
            head[k]=prompt(tok,msgs(extra[k]))
        assert len({len(head[k]) for k in extras})==1,(r['q'],{k:len(x) for k,x in head.items()})
    tail=encode(tok,'\n<|im_start|>user\n'+REQ+'<|im_end|>\n<|im_start|>assistant\n')
    obj=dict(i=c['i'],q=c['q'],u=c['u'],cluster=c['cluster'],s=c['split'],msg=msgs(''),
             suffix=tail,review=REQ,head=head,private=extra)
    if include_truth:obj['gold']=encode(tok,r['reference'])+[151645]
    return obj

def run(out,source,panel):
    top=read(use(panel,'verified.json'))
    assert top['plan']==sha(ROOT/'研究约定.md') and top['roles']==read(use(source,'verified.json'))
    table={r['q']:r for r in rows(use(source,'samples.jsonl'))}
    terms={r['q']:r for r in rows(prior('algebra02','samples.jsonl')) if r['active']}
    tok=Tokenizer.from_file(str(TOK))
    assert sha(TOK)=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    assert encode(tok,'<|im_end|>')==[151645]
    sample=rows(use(panel,'samples.jsonl'))
    tasks={}
    for c in sample:
        key=c['q'];r=table[key];t=terms[key]
        a=render(tok,c,r,t,c['split']!='ext')
        b=render(tok,c,dict(r,base=-998,reference='hidden'),{},False)
        assert a['head']['P']==b['head']['P'] and a['msg']==b['msg']
        assert all('-998' not in z['content'] for z in a['msg'])
        tasks[c['i']]=a
    lines(out/'samples.jsonl',tasks.values())
    names=['fit_one','fit','screen','ext']
    stats={}
    for name in names:
        part=[tasks[c['i']] for c in rows(use(panel,name+'.jsonl'))]
        lines(out/(name+'.jsonl'),part)
        stats[name]=dict(n=len(part),max_prompt=max(max(len(i) for i in a['head'].values()) for a in part),
             max_target=max(len(a.get('gold',[])) for a in part))
    write(out/'verified.json',dict(plan=top['plan'],n=stats,panel=panel,roles=source,tokenizer=sha(TOK),
             teacher='N,W,M',api=0,steps=0))
    print(stats)
