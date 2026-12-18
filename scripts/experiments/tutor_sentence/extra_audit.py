"""Distinct after-inspection retention arm. Never overwrite the three prespecified comparisons."""
from .panel import *
from .objective import plan
from ..tutor_admit.assess import p_exact
from ..tutor_admit.explicit import status
from ..tutor_repair.task import status as parse
from ..tutor_admit.progress import ledger
def audit(o,train,run,test):
    b=o.parent;o.mkdir()
    v=b/run
    assert read(v/'entry.json')['plan']==digest(b/'再犯验证.md')
    assert read(v/'done.json')['reset'] and all(digest(v/k)==h for k,h in read(v/'done.json')['sha'].items())
    assert read(v/'bound.json')==read(b/train/'bound.json')
    s=rows(v/'steps.jsonl')
    assert len(s)==6 and [x['step'] for x in s]==list(range(4,10))
    assert all(t['grad']>0 and t['nonzero']==392 and t['change']>0 and t['lr']==2e-5 and t['frozen'] for t in s)
    assert s[0]['pre']==read(b/train/'done.json')['meta']['common1']['end']
    assert all(x['pre']==y['post'] for x,y in zip(s[1:],s[:-1]))
    seed=rows(b/'build01/examples.jsonl')
    updates=rows(v/'updates.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    base=rows(b/train/'schedule.jsonl')
    changes=[]
    for j,(tag,arm,reference,proof,stage) in enumerate([('retain2','live2','common1','proof04',train+'_grade_common1'),
                                                       ('retain','live','retain2','proof_next','grade_retain2')]):
        qstate=read(b/proof/'state.json')
        prior={x['i']:x for x in rows(b/(stage+'_score')/'audit.jsonl')}
        sched=rows(v/'schedule.jsonl')[j]
        assert sched['feedback']==digest(b/proof/'state.json') and sched['active']==qstate['active']
        assert sched['pre']==s[j*3]['pre'] and s[j*3+2]['post']==updates[j]['end']
        assert digest(v/(tag+'_adapter/adapter_model.safetensors'))==updates[j]['model']
        assert digest(v/(tag+'.pt'))==updates[j]['state']
        gen=rows((b/train if j==0 else v)/(reference+'.jsonl'))
        contrast=next(x['codes'] for x in base if x['key']==arm)
        group=[x for x in rows(v/'tokens.jsonl') if x['tag']==tag]
        for t,x,y in zip(seed,group,gen,strict=True):
            i=t['i'];code=sched['codes'][str(i)]
            assert t['i']==x['i']==y['i'] and y['content']==prior[i]['text']
            assert x['code']==code and min(x['l1'])>0 and x['scale']==.25
            assert code==qstate['codes'][str(i)] or qstate['codes'][str(i)]=='?'
            _,cut,labels,w=plan(t,code)
            assert x['labels']==labels and x['cut']==cut and x['w']==w
            if i in sched['active']:assert 'M' in code
            if code!=contrast[str(i)]:changes.append([tag,i,contrast[str(i)],code])
        outputs=rows(v/(tag+'.jsonl'))
        for x,t in zip(outputs,seed if j==0 else rows(b/'panel01/reserve.jsonl'),strict=True):
            assert x['prompt']==t['prompt'] and x['id']==t['id'] and x['prediction']==t['prediction']
            assert x['content']==tok.decode(x['tokens'],skip_special_tokens=True)
            assert all(x[k]==a for k,a in parse(t,x['content']).items())
    raw=rows(b/(test+'_score')/'audit.jsonl')
    extra=rows(b/'extra01_score/audit.jsonl')
    eq=[]
    for x,t,y in zip(extra,rows(b/'panel01/reserve.jsonl'),rows(v/'retain.jsonl'),strict=True):
        assert x['i']==t['i'] and x['text']==y['content']
        assert x['linked']==(x['use'] and x['ok'] and status(t,x['text']))
        for a in raw:
            if (x['i'],x['text'])==(a['i'],a['text']):eq.append(dict(i=x['i'],other=a['name'],old=a['code'],new=x['code']))
    summary=[]
    for k in ['parent_replay','plain','fixed','live']:
        ref=[x for x in raw if x['name']==k]
        for field in ['linked','checked','math','assume','history','direct']:
            ds=[int(a[field])-int(t[field]) for a,t in zip(extra,ref,strict=True)]
            summary.append(dict(k=k,field=field,rise=ds.count(1),fall=ds.count(-1),p=p_exact(ds)))
    z=dict(changes=changes,same_text=eq,metrics=read(b/'extra01_score/summary.json')['counts'],paired=summary,
        ntoken=sum(x['tokens'] for x in s)+read(b/'build01/manifest.json')['count'],peak=max(x['peak'] for x in s),
        last=updates[-1])
    write(o/'verified.json',z);print(z['metrics'],changes,eq)
if __name__=='__main__':
    if sys.argv[1]=='ledger':ledger(Path(sys.argv[2]))
    else:audit(Path(sys.argv[1]),*sys.argv[2:])
