"""Create an auditable, outcome-blind-to-this-run panel of complete next-step contrasts."""
from collections import Counter,defaultdict
import csv,re,ast,operator,difflib
from fractions import Fraction
from .common import *
EXCLUDE={3:'标题未闭合且只问距离',44:'差额与总短缺在原稿中混写',48:'梯形定义与选项语境歧义',63:'效率所指主体不清，旧标截句不足以定错',
 70:'题干混入有误的演算',73:'拆分次序与整数范围未明确',78:'题干附有错误示范，引入独立干扰'}
REASON={8:'固定5为底时腰等于8确实不超过8，撤销旧错误分层',14:'末尾截断，未保留第二个边界',15:'混合了截断算例，保留前面完整的整除判据',
 18:'前段误谈苹果和倍数，仅用后续明确错式',19:'举例中的舍入说法含混',20:'末句混合多种要求，弃掉后缀',24:'在不当的量纲说法之前停止',
 30:'空括号未构成确定的等式',37:'最短车可能指车身长度，弃掉前一条',40:'前句可能多算了一个字母，仅用后一条',47:'前段转移对象不明，保留末句错误',57:'第二棒可选人数的问题合理，改判为数学上可行'}
# Sensitivity: omit prefixes that are questions rather than affirmative statements, or ambiguity / terminal.
WEAK_P={5,7,9,11,12,13,14,16,19,21,22,24,27,31,32,39,41,43,45,51,57,62,64,65,66,72,77}
WEAK_E={5,13,37,40,41,47,54,59}
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
      ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Eq:operator.eq,ast.NotEq:operator.ne}
def evaluate(expr):
    def rec(node):
        if isinstance(node,ast.Constant) and type(node.value) is int:return Fraction(node.value)
        if isinstance(node,ast.BinOp):return OPS[type(node.op)](rec(node.left),rec(node.right))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return -rec(node.operand)
        if isinstance(node,ast.Compare) and len(node.ops)==1:return OPS[type(node.ops[0])](rec(node.left),rec(node.comparators[0]))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            return {'int':int,'min':min}[node.func.id](*(rec(z) for z in node.args))
        raise ValueError(expr)
    return rec(ast.parse(expr,mode='eval').body)
def bank():
    data=list(csv.DictReader((DATA/'steps.psv').read_text('utf8').splitlines(),delimiter='|'))
    fields={}
    for a in data:
        assert None not in a and all(a.values())
        for k in ('p','e','idx'):a[k]=int(a[k])
        assert a['idx'] not in fields
        truth,yes,no=[evaluate(a[k]) for k in ('truth','good','bad')]
        assert truth==yes and truth!=no,a
        a['check']=[str(truth),str(yes),str(no)]
        assert all(x.endswith('。') and x not in a['note'] and len(encode(x))>=12 for x in (a['valid'],a['invalid']))
        x,y=encode(a['valid']),encode(a['invalid'])
        a['edits']=sum(max(v-u,q-p) for t,u,v,p,q in difflib.SequenceMatcher(None,x,y).get_opcodes() if t!='equal')
        assert a['edits']>=2,a
        fields[a['idx']]=a
    assert sorted([*fields,*EXCLUDE])==list(range(79))
    return fields
def contexts():
    hand=BASE/'tutor_handoff_20261216_r1/pack02/train.jsonl'
    labels=Path('data/pa_opsd/tutor_handoff_20261216/train.txt')
    training=PANEL/'sft420.jsonl'
    rolls=PARENT/'rollouts.jsonl'
    assert sha(training)=='8e4abd5ffa92d43ebf096c43294dc808ecb62a452824e94dce02a2557800dbca'
    assert sha(rolls)=='d9464115bfdaf69a6465572683a9e4b6ddc8cb021de3328491485868f388ae49'
    head,*tags=labels.read_text('utf8').splitlines()
    assert sha(hand)==head=='5b6c381ee2285e985fe31cc5c744c504a154205c5596333718e71e6a246220f8'
    assert sha(labels)=='ee8d13a8db82a08bd762a002e85504f79ac866ecd128a173b34907c97b38fe48'
    source=BASE/'step_state_20261218_r1/inventory01'
    files=[seal(source/(n+'.jsonl')) for n in ('samples','events','labels','items')]
    users,events,y,items=map(rows,files)
    people={r['id']:r for r in users}
    items={v['q']:v for v in items}
    forms=rows(training);logs=rows(rolls)
    assert len(people)==len(forms)==len(logs)==len({x['id'] for x in forms})==420
    for a,r in zip(forms,logs,strict=True):
        assert r['id']==a['id'] and r['prompt']==prompt(a['public']) and decode(r['tokens'])==r['response']
        u=people[r['id']];k=u['u'];raw=a['public'][1]['content']
        q=u['current'];date=u['time']
        assert raw.startswith('当前题\n['+q+']\n') and '时间: '+date+'\n结果: 错误\n学情记录' in raw
        assert '\n预测诊断：'+a['prediction']+'\n' in raw
        history=json.loads(raw.split('学情记录\n')[1].split('\n预测诊断')[0])['可引用历史']
        assert not set(r['tokens'][:-1])&{151643,151644,151645}
        verified=[]
        for text in history:
            old=text.splitlines()[0][1:-1];t=text.split('时间: ')[-1].splitlines()[0];correct=text.split('结果: ')[-1]
            assert t<date and correct in ['正确','错误']
            matches=[a['i'] for a in events[(k-1)*199:k*199] if (a['q'],a['t'],a['u'])==(old,t,k) and y[a['i']]['y']==int(correct=='正确')]
            assert matches and text.startswith(items[old]['raw']+'\n时间: '),(k,old)
            verified.append(dict(q=old,t=t,correct=correct,events=matches,cluster=items[old]['cluster']))
        r.update(u=k,q=q,cluster=items[q]['cluster'],history=verified,public=a['public'],prediction=a['prediction'])
    records=[]
    for idx,(t,line) in enumerate(zip(rows(hand),tags,strict=True)):
        j,z=line.split()
        assert int(j)==idx
        r=logs[t['i']-1]
        assert r['q']==t['q'] and tokenizer().decode(r['tokens'],skip_special_tokens=True)==t['t']
        records.append((t,r,list(map(lambda x:int(x,36),z))))
    return records,logs,{str(f):sha(f) for f in [rolls,labels,hand,training,DATA/'steps.psv',TOK]+files}
def prefix(r,t,j):
    # Preserve sampled IDs even when decode/encode is not a round trip.
    s=t['t'][:t['ends'][j-1]]
    ids=r['tokens']
    k=next(i for i in range(1,len(ids)+1) if decode(ids[:i]).startswith(s))
    x=decode(ids[:k])
    assert x.strip()==s.strip() and '\ufffd' not in x and 151645 not in ids[:k]
    return dict(text=x,ids=ids[:k],idx=j,reencoded_changed=(encode(x)!=ids[:k]),next=ids[k:k+1],terminal=(not ids[k:] or ids[k]==151645))
def run(out):
    fields=bank()
    records,logs,inputs=contexts()
    meta=[];examples=[]
    for idx,(t,r,tag) in enumerate(records):
        z=dict(idx=idx,u=r['u'],q=r['q'],old=tag,cluster=r['cluster'],info=EXCLUDE.get(idx,REASON.get(idx,'')))
        meta.append(z)
        if idx in EXCLUDE:continue
        a=fields[idx]
        assert a['q']==r['q'] and ((tag[:2]==[a['p'],a['e']])==(idx not in REASON)),idx
        assert (a['p'] or a['e']) and (not a['e'] or a['p']<a['e'])
        z.update(p=a['p'],e=a['e'])
        prefixes={'empty':dict(ids=[],text='',idx=0,strict=False)}
        for k in ('p','e'):
            if a[k]:
                d=prefix(r,t,a[k])
                d['strict']=not d['terminal'] and idx not in (WEAK_P if k=='p' else WEAK_E)
                prefixes[k]=d
        examples.append(dict(**z,id=r['id'],draft_index=t['i'],question=t['stem'],annotation=a,
                     history=r['history'],public=r['public'],prompt=r['prompt'],prefixes=prefixes))
    assert len(examples)==len({x['u'] for x in examples})==len({x['q'] for x in examples})
    summary=dict(api=0,steps=0,sources=inputs,trajectories=len(logs),eligible=len(examples),clusters=len(set(x['cluster'] for x in examples)),
       count=Counter(k for a in examples for k in a['prefixes']),paired=sum(a['p']*a['e']>0 for a in examples),
       changed=sum(d.get('reencoded_changed',0) for a in examples for d in a['prefixes'].values()),
       terminal=sum(d.get('terminal',0) for a in examples for d in a['prefixes'].values()),
       short=Counter(k for a in examples for k,d in a['prefixes'].items() if d['strict']))
    lines(out/'samples.jsonl',meta);lines(out/'observations.jsonl',examples)
    write(out/'summary.json',summary)
    print({k:v for k,v in summary.items() if k!='sources'})
