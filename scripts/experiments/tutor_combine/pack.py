from .plan import *
def views(b,src):
    d=b/src;zs=rows(d/'answers.jsonl')
    assert read(d/'done.json')['sha']==digest(d/'answers.jsonl') and read(d/'config.json')['inputs']==digest(d/'jobs.jsonl')
    plans={};fail=[]
    for x,y,w in zip(jobs(),rows(d/'jobs.jsonl'),zs,strict=True):
        assert x==y and y['k']==w['k']
        key=x['i'],x['kind']
        if not w['ok']:plans[key]='';fail.append(list(key));continue
        validate_step(w['value'],x)
        plans[key]='\n第一步　'+w['value']['step']
    assert len(plans)==60
    out={}
    for t in cohort():
        i=t['i'];u=select_old(t);qid=q(u)
        outcome='做对' if qid in facts(t)[1] else '做错'
        oldtext=u.split('知识点:')[0].split('\n',1)[1].strip()
        assert oldtext and ('结果: 正确' in u)==(outcome=='做对')
        rec='\n旧题['+qid+']学生'+outcome+'，题中写着「'+oldtext+'」'
        out[i]=dict(plain='',record=rec,base=plans[i,'base'],record_base=rec+plans[i,'base'],
               skill=plans[i,'skill'],record_skill=rec+plans[i,'skill'])
    return out,fail
def pack(o,stage):
    b=o.parent;o.mkdir();tok=Tokenizer.from_file(str(TOK))
    tails,failed=views(b,stage)
    body=cohort();sizes=Counter()
    for t in body:
        old=select_old(t)
        add(o/'frozen.jsonl',dict(i=t['i'],id=t['id'],qid=facts(t)[0],record=q(old),clean=t['clean'],parts=tails[t['i']]))
        for key in PHASES:
            z=encode(t,tails[t['i']][key],tok)
            assert z['public'][1:]==t['public'][1:] and len(z['prompt'])+192<4096
            sizes[key]+=len(z['prompt'])-len(t['prompt'])
            add(o/(key+'.jsonl'),z)
    origin=ROOT/'fit01_in'
    assert digest(origin/'replay.jsonl')==read(origin/'manifest.json')['files']['replay.jsonl']
    shutil.copyfile(origin/'replay.jsonl',o/'replay.jsonl')
    live=digest(A/'weights/pull03/live/adapter_model.safetensors')
    assert live==read(A/'audit_cycle03/ok.json')['receipts']['live']['sha']
    parent=digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert parent==read(b/'binding.json')['parent']
    m=dict(stage=o.name.removesuffix('_in'),seed=1216,parent=parent,live=live,plan=digest(b/'预注册.md'),models=MODELS,arms=PHASES,
      batch=10,limit=192,steps=0,api=0,files={f.name:digest(f) for f in o.iterdir()},source=stage,fail=failed,
      added=dict(sizes),code={'worker.py':digest(HERE/'worker.py')})
    write(o/'manifest.json',m);print('fail',failed,'lens',sizes)
if __name__=='__main__':pack(Path(sys.argv[1]),sys.argv[2])
