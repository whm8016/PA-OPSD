"""Read generator files only after teacher weight audit. Anonymous review."""
from .prepare import *
from ..tutor_recover.study import encode
from ..tutor_admit.assess import blind,labels,judge,p_exact
from ..tutor_admit.explicit import status
from collections import Counter
def inputs(o,notes):
    b=o.parent;d=b/notes;p=b/'panel01'
    tok=Tokenizer.from_file(str(TOK))
    assert read(d/'done.json')['sha']==digest(d/'answers.jsonl')
    assert read(d/'config.json')['inputs']==digest(d/'jobs.jsonl')
    jobs={x['k']:x for x in rows(d/'jobs.jsonl')}
    bank={x['k']:x['value']['note'] for x in rows(d/'answers.jsonl') if x['ok']}
    orig=b/'notes01'
    assert digest(orig/'answers.jsonl')==read(orig/'done.json')['sha']
    assert digest(orig/'jobs.jsonl')==read(orig/'config.json')['inputs']
    jobs.update({x['k']:x for x in rows(orig/'jobs.jsonl') if x['arm']=='off'})
    bank.update({x['k']:x['value']['note'] for x in rows(orig/'answers.jsonl') if x['ok'] and x['k']%2==0})
    ts=rows(p/'gate.jsonl')
    assert len(bank)==len(jobs)==2*len(ts)==24
    assert digest(p/'gate.jsonl')==read(p/'receipt.json')['files']['gate.jsonl']
    o.mkdir()
    for j,t in enumerate(ts):
        encode(t,'',tok)
        assert jobs[2*j]['messages'][1]==jobs[2*j+1]['messages'][1]
        assert jobs[2*j+1]['messages'][0]['content']==jobs[2*j]['messages'][0]['content']+'\n参考从真实教学草稿总结的经验。'+json.dumps(skill(b),ensure_ascii=False)
        for k in [2*j,2*j+1]:
            assert jobs[k]['i']==t['i'] and jobs[k]['target']==target(t)
            mark='做对' if target(t) in facts(t)[1] else '做错'
            tail=f"\n请先提到你之前{mark}的[{target(t)}]，具体说出那道题的一步数学关系，再引导本题第一步。照下面的备课笔记直接给学生讲，结尾留给学生回答。\n"+bank[k]
            y=encode(t,tail,tok)
            assert y['public'][1:]==t['public'][1:]
            add(o/'prompts.jsonl',dict(y,arm=jobs[k]['arm']))
    write(o/'manifest.json',dict(plan=digest(b/'预注册.md'),notes=digest(d/'answers.jsonl'),sha={'prompts.jsonl':digest(o/'prompts.jsonl')}))
def review(o,stage,src):
    b=o.parent;d=b/stage;p=b/src
    z=read(d/'done.json')
    assert z['steps']==0 and z['manifest']==digest(p/'manifest.json') and z['sha']==digest(d/'drafts.jsonl')
    assert all(x['weights_unchanged'] for x in rows(d/'checks.jsonl'))
    data={'off':[],'on':[]}
    for t,y in zip(rows(p/'prompts.jsonl'),rows(d/'drafts.jsonl'),strict=True):
        assert all(t[k]==y[k] for k in ('id','prediction','prompt','i'))
        data[t['arm']].append(y)
    o.mkdir();blind(o,rows(b/'panel01/gate.jsonl'),data)
def score(o,stage,dk):
    by=labels(o,stage,dk)
    ts=rows(o.parent/stage/'people.jsonl')
    table={};ds=[]
    for a in ['off','on']:
        c=Counter()
        for t in ts:
            x=by[t['i'],a]
            ok=x['ok'] and status(t,x['text'])
            x.update(target=target(t),checked=ok,linked=ok and target(t) in x['link'])
            add(o/'all.jsonl',x)
            c.update({k:int(x[k]) for k in ['linked','checked','ok','use','math','assume','history','direct','unclear','limit']})
        table[a]=dict(c)
    ds=[int(by[t['i'],'on']['linked'])-int(by[t['i'],'off']['linked']) for t in ts]
    a,c=table['off'],table['on']
    passed=sum(ds)>=3 and c['checked']>=a['checked'] and not (a['unclear']+c['unclear']) and all(c[k]<=a[k] for k in ['math','assume','history','direct'])
    result=dict(table=table,passed=passed,gains=ds.count(1),losses=ds.count(-1),p_two_sided=p_exact(ds),sha=digest(o/'all.jsonl'))
    write(o/'result.json',result);print(result)
def dk(o,stage):campus(lambda:judge(o,stage))
if __name__=='__main__':
    if sys.argv[1] in ['inputs','review','score']:globals()[sys.argv[1]](Path(sys.argv[2]),*sys.argv[3:])
    else:main(dk)
