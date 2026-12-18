"""Text-only comparison, a supervised independent relation model, and mechanical outcome lookup."""
from collections import Counter
import re
from .coach import TOKEN,Tokenizer,LABELS
from .panel import KINDS,body
from .io import rows,lines,write,read,use,sha
from . import SEED,DIR
def rule(text):
    if text.count('每')>=2 and re.search('余|剩|多|恰|正好|刚好|缺|还差|不够|少|完',text):
        return '3'
    if re.search('年龄和|年龄之和|共有|一共|合计|总共|总数是|总和|之和|和[为是等]|加起来|共[0-9]|共有|共花|两人共|共重',text):
        return '1'
    if re.search('年龄差|相差|之差|同样多|一样|相同|相等|正好一样多|[比距][^,。.，]{1,9}[多少大轻重小高低贵便宜][^,。.，]{0,4}[0-9]',text):
        return '2'
    if re.search('其中|[养有]了?[0-9]+[^,.]{0,4},',text) and '倍' in text:return '1'
    return '?'
def action(c,links,ok):
    return c+''.join(('1' if y else '2') if v==c else '0' for v,y in zip(links,ok,strict=True))
def project(code,ok):
    return code[0]+''.join(('1' if y else '2') if j!='0' else '0' for j,y in zip(code[1:],ok,strict=True))

def run(out,panel):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from .action_score import summary
    tok=Tokenizer.from_file(str(TOKEN))
    q=rows(use(panel,'math.jsonl'))
    full={x['q']:x for x in rows(use('algebra02','samples.jsonl')) if not x['aux']}
    assert len(full)==325
    known={x['q']:str(KINDS[x['operation']]) for x in q}
    assignments=[dict(q=k,text=body(x['body']),truth=known.get(k,'?'),rule=rule(body(x['body']))) for k,x in full.items()]
    lines(out/'all.jsonl',assignments)
    groups={}
    for s,sub in [('all',assignments),('inside',[x for x in assignments if x['truth']!='?']),('outside',[x for x in assignments if x['truth']=='?'])]:
        groups[s]=dict(n=len(sub),covered=sum(x['rule']!='?' for x in sub),
                  ok=sum(x['rule']!='?' and x['truth']==x['rule'] for x in sub),table=Counter(x['truth']+x['rule'] for x in sub))
    tr=[x for x in q if not x['held']]
    labels=[known[x['q']] for x in tr]
    majority=Counter(labels).most_common(1)[0][0]
    outmap={r['q']:dict(rule=rule(r['body']).replace('?',majority),constant=majority,oracle=known[r['q']]) for r in q}
    for mode in ('text','tags','joint'):
        def doc(x):return (' '.join(full[x['q']]['label']) if mode!='text' else '')+' '+(x['body'] if mode!='tags' else '')
        model=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True),
                            LogisticRegression(C=8.,max_iter=500,random_state=SEED))
        model.fit([doc(x) for x in tr],labels)
        clf=model[-1]
        assert np.all(clf.n_iter_<500)
        for x,p in zip(q,model.predict([doc(x) for x in q])):outmap[x['q']][mode]=str(p)
    held=[v for k,v in outmap.items() if k not in {x['q'] for x in tr}]
    names=list(held[0]);counts={k:sum(x[k]==x['oracle'] for x in held) for k in names}
    tasks=[]
    for r in q:
        chat=[dict(role='system',content="""判断小学应用题核心等量关系，选择以下三种关系中最直接的那个。只回答一个数字。
1 两量相加求总量，包含利用和求份数。
2 两量相减求差量，包含相差、一样多或变化后相等。
3 用两种分配方案分别表示同一总量，比较盈亏。"""),
            dict(role='user',content=r['body']+'\n只写一个数字。')]
        t=''.join('<|im_start|>'+r['role']+'\n'+r['content']+'<|im_end|>\n' for r in chat)+'<|im_start|>assistant\n'
        tasks.append(dict(i=int(r['q']),order=0,arm='single',chat=chat,ids=tok.encode(t).ids))
    lines(out/'samples.jsonl',tasks)
    write(out/'mapping.json',outmap)
    write(out/'checks.json',dict(groups=groups,n=len(held),correct=counts,plan=sha(DIR/'separate.py'),majority=majority,
                              train=[x['q'] for x in tr],source=panel))
    print(groups,counts,majority)
