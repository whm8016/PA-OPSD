"""Follow-up after error review, a 2x2 prompt comparison without judge calls."""
from .panel import root,here,read,obj,sha,prompt,line,dump,diagnosis,rel,it
from .anchor import audit as anchor_audit
import sys,random,json,re
def inputs():
    data={}
    for folder in ['plan01','plananchor01']:
        inputs={(x['i'],x['arm']):x['chat'] for x in read(root/folder/'tasks.jsonl')}
        for r in read(root/folder/'cases.jsonl'):
            if r['new']:
                for k in 'MT':
                    if k in r['slots']:data[r['row'],k]=inputs[r['row'],r['slots'][k]]
    return data
def title(r):
    a=r['new'];p=rel[a,r['qid']]
    return '答对过的旧题类型为'+p['old_type']+'，所求为'+(it[a]['goal'] or p['old_type'])+'。'
def parts(t):
    u,v=t.split('\n学情记录\n')
    c,z=v.split('\n预测诊断：')
    return u,json.loads(c),z
def build(out):
    m=obj(root/'plananchor01/plan.json')
    inp=inputs()
    cases=[x for x in read(root/'plan01/cases.jsonl') if x['new']]
    tasks=[]
    for r in cases:
        i=r['row']
        for a,b in [('M','S'),('T','U')]:
            system,user=inp[i,a]
            first,card,last=parts(user['content'])
            old=card['可引用历史'][0]
            card['可引用历史']=[title(r)+'\n知识点: '+old.split('\n知识点: ')[1]]
            chat=[system,dict(role='user',content=first+'\n学情记录\n'+json.dumps(card,ensure_ascii=False)+'\n预测诊断：'+last)]
            tasks.append(dict(i=i,arm=b,chat=chat,prompt=prompt(chat)))
        line(out/'cases.jsonl',dict(r,slots={'S':'S','U':'U'},title=title(r)))
    random.Random(42).shuffle(tasks)
    for t in tasks:line(out/'tasks.jsonl',t)
    m['files'].update({str(f):sha(f) for f in (here/'abstract.py',root/'plananchor01/plan.json')})
    m.update(arms=['S','U'],rows=[r['row'] for r in cases if not r['stress']],stress=[r['row'] for r in cases if r['stress']],smoke=[320,50],n=len(tasks),max_prompt=max(len(x['prompt']) for x in tasks),tasks=sha(out/'tasks.jsonl'),cases=sha(out/'cases.jsonl'),primary='Mechanism review, no scoring. S vs M and U vs T replace only the historical stem with the task type and goal.')
    dump(out/'plan.json',m)
    dump(out/'diagnosis.json',diagnosis(out,m['rows']))
def audit(dest):
    assert anchor_audit(root/'plananchor01')==obj(root/'auditanchor01.json')
    m=obj(dest/'plan.json')
    assert m['cap']==0 and sha(dest/'tasks.jsonl')==m['tasks'] and sha(dest/'cases.jsonl')==m['cases']
    src=inputs()
    rows={r['row']:r for r in read(dest/'cases.jsonl')}
    out={(t['i'],t['arm']):t for t in read(dest/'tasks.jsonl')}
    assert len(out)==m['n']==len(src)==72 and len(rows)==36
    for i,r in rows.items():
        for a,b in [('M','S'),('T','U')]:
            t=out[i,b];full=src[i,a]
            assert full[0]==t['chat'][0] and prompt(t['chat'])==t['prompt'] and len(t['prompt'])<32768-192
            f,c,l=parts(full[1]['content'])
            ff,cc,ll=parts(t['chat'][1]['content'])
            old=c.pop('可引用历史');new=cc.pop('可引用历史')
            assert (f,c,l)==(ff,cc,ll) and len(old)==len(new)==1
            assert old[0].split('\n知识点: ')[1]==new[0].split('\n知识点: ')[1]
            assert new[0].split('\n')[0]==title(r) and not re.search('[0-9]',title(r))
    return dict(n=m['n'],plan=sha(dest/'plan.json'),updates=0,api=0)
if __name__=='__main__':
    out=root/sys.argv[1];out.mkdir()
    build(out)
    x=audit(out);dump(root/(sys.argv[2]+'.json'),x);print(x)
