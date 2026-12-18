"""Verify the student, teacher, and DK outputs offline, retain missing judgments."""
from .probe import *
from .score import summarize,admission,p_exact,grade
from .judge import SYSTEM,validate
from .dk import batch,main
from ..tutor_claim.audit import verify_output
import hashlib
def audit(o,stage):
    b=o.parent;o.mkdir()
    f=b/stage;d=f/'result';src=b/(stage+'_in')
    assert read(f/'returned.json')==dict(rc='0',sha=digest(f/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert m['parent']==c['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert c['base']==read(REF/'config.json')['base'] and c['code']==read(REF/'config.json')['code']
    assert c['seed']==m['seed']==1216 and c['input']==digest(src/'manifest.json') and c['stage']==stage
    assert done['entry']==m['code']['worker.py']==digest(f/'worker.py') and done['disabled']=={'live':0,'base':196}
    assert digest(b/'自动经验验证.md')==c['plan']==m['plan']
    assert c['lr']==done['api']==done['steps']==0
    for name,h in done['hashes'].items():assert digest(d/name)==h
    for name,h in m['files'].items():assert digest(src/name)==h
    tok=Tokenizer.from_file(str(TOK))
    for t,x in zip(rows(src/'replay.jsonl'),rows(d/'replay.jsonl'),strict=True):
        verify_output(t,x,tok,192);assert t['expected']==x['tokens']
    assert digest(src/'replay.jsonl')==digest(b/'fit02_in/replay.jsonl')
    ts=cohort();tails=read(src/'tails.json')
    assert ts==rows(src/'plain.jsonl') and tails==dict(plain='',generic=GEN,skill=GEN+'\n备课经验：'+skill(b,m['source']))
    data={}
    for key in ('live','base'):
        for arm in m['arms']:
            name=key+'_'+arm;ys=rows(d/(name+'.jsonl'))
            for t,x,y in zip(ts,rows(src/(arm+'.jsonl')),ys,strict=True):
                assert privileged(t,tails[arm],tok)==x
                verify_output(x,y,tok,192)
            data[name]=ys
    blind(o,ts,data)
def blind(o,ts,data):
    unique={};links=[]
    for arm,ys in data.items():
        for t,y in zip(ts,ys,strict=True):
            assert t['id']==y['id']
            k=hashlib.sha256((t['id']+'|'+y['content']).encode()).hexdigest()
            unique[k]=dict(key=k,i=t['i'],q=facts(t)[0],text=y['content'])
            links.append(dict(key=k,i=t['i'],name=arm,n=len(y['tokens']),limit=len(y['tokens'])==192,outside=y['outside']))
    x=list(unique.values());random.Random(121705).shuffle(x)
    for j,t in enumerate(x,1):t['j']=j;add(o/'blind.jsonl',t)
    for z in links:add(o/'links.jsonl',dict(z,j=unique[z['key']]['j']))
    for t in ts:add(o/'people.jsonl',t)
    stats=dict(passed=True,n=len(links),unique=len(x),blind=digest(o/'blind.jsonl'),links=digest(o/'links.jsonl'),people=digest(o/'people.jsonl'))
    write(o/'passed.json',stats);print(stats)
def judge(o,stage):
    a=o.parent/stage;z=read(a/'passed.json')
    assert z['passed'] and z['blind']==digest(a/'blind.jsonl') and z['people']==digest(a/'people.jsonl')
    ts={x['i']:x for x in rows(a/'people.jsonl')}
    jobs=[]
    for v in rows(a/'blind.jsonl'):
        t=ts[v['i']];u=elements(t)
        item=dict(当前题=u[0],可见历史=u[1:],导师原文=v['text'])
        jobs.append(dict(k=v['j'],allowed=sorted(facts(t)[1]|facts(t)[2]),messages=[
             dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(item,ensure_ascii=False))]))
    batch(o,jobs,validate,budget=3000,workers=1 if stage=='subset01' else 4)
def labels(o,stage,dk):
    b=o.parent;o.mkdir();a=b/stage
    z=read(a/'passed.json')
    assert z['passed'] and z['blind']==digest(a/'blind.jsonl') and z['links']==digest(a/'links.jsonl')
    bank={v['j']:v for v in rows(a/'blind.jsonl')}
    lab=b/dk
    assert read(lab/'done.json')['sha']==digest(lab/'answers.jsonl') and read(lab/'config.json')['inputs']==digest(lab/'jobs.jsonl')
    ys={v['k']:v for v in rows(lab/'answers.jsonl')}
    assert set(ys)==set(bank)
    if stage=='audit_fit02':
        ts,pairs=select()
        priv={i:set(u) for p in pairs for i,u in zip(p['ids'],p['private'],strict=True)}
    else:ts=rows(a/'people.jsonl')
    people={t['i']:t for t in ts}
    for j in rows(lab/'jobs.jsonl'):
        w=bank[j['k']];u=elements(people[w['i']])
        assert j['messages'][0]['content']==SYSTEM
        assert json.loads(j['messages'][1]['content'])==dict(当前题=u[0],可见历史=u[1:],导师原文=w['text'])
    by={}
    for z in rows(a/'links.jsonl'):
        i=z['i'];x=ys[z['j']];u=bank[z['j']]
        assert i==u['i'] and z['key']==u['key']
        v=x.get('value',dict(errors=['?'],links=[],reason='请求失败'))
        code=''.join(v['errors']) or ('O+' if v['links'] else 'O')
        t=dict(z,text=u['text'],q=u['q'],code=code,reason=v['reason'],link=v['links'],**grade(code))
        if stage=='audit_fit02':t['private']=bool(set(v['links'])&priv[i])
        assert (i,z['name']) not in by
        by[i,z['name']]=t;add(o/'items.jsonl',t)
    return by
def report(o,stage,dk):
    by=labels(o,stage,dk)
    if stage=='audit_fit02':
        ts,pairs=select();r=summarize(pairs,by);gate=admission(r)
        ref=rows(o.parent/'score01/items.jsonl')
        agree=Counter((t['ok'],by[t['i'],t['name']]['ok']) for t in ref)
        result=dict(table=r,gate=gate,agreement={str(k):v for k,v in agree.items()})
        print(gate,result['agreement'])
    else:
        panel=rows(o.parent/stage/'people.jsonl')
        r=stats(by);gate={}
        for key in ('base','live'):
            sk=r[key+'_skill'];g=r[key+'_generic']
            ds=[int(by[t['i'],key+'_skill']['ok'])-int(by[t['i'],key+'_generic']['ok']) for t in panel]
            gate[key]=dict(passed=sum(ds)>=3 and sk['ok']>r[key+'_plain']['ok'] and all(sk[f]<=g[f] for f in ['math','assume','history']) and sk['use']>=g['use'],
               gains=ds.count(1),losses=ds.count(-1),p=p_exact(ds),bonferroni=min(1,2*p_exact(ds)))
        result=dict(table=r,gate=gate);print(gate)
    write(o/'summary.json',result)
    for k,x in r.items():print(k,*[x[m] for m in ['ok','use','math','history','assume','missing','direct','limit','unclear']])
def stats(by):
    r={}
    for name in sorted({k for i,k in by}):
        ts=[v for (i,k),v in by.items() if k==name]
        r[name]=dict(n=len(ts),**{f:sum(t[f] for t in ts) for f in [*grade('O'),'limit','outside']})
    return r
def run(o,op,*args):{'audit':audit,'judge':judge,'report':report}[op](o,*args)
if __name__=='__main__':main(run)
