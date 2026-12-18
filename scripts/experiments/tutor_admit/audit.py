"""Compare each response to the tokenized ordinary or privileged input. No API."""
from .plan import *
from ..tutor_claim.audit import verify_output
import hashlib
def diag(o):
    b=o.parent;o.mkdir()
    f=PRE.parent/'strict_history_pair_train420_20261210_r2/citation_targets.jsonl'
    truth={t['id']:t for t in rows(f)}
    vs=rows(b/'fit02_in/plain.jsonl')
    labels=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    mat=[[0]*5 for _ in labels]
    assert len(truth)==420 and len(vs)==30
    for t in vs:
        x=truth[t['id']];v=t['prediction']
        assert str(x['current_qid'])==facts(t)[0] and split(t)[2].startswith(v)
        mat[labels.index(x['gold'])][labels.index(v) if v in labels else 4]+=1
        add(o/'matched.jsonl',dict(i=t['i'],q=facts(t)[0],gold=x['gold'],fixed=v))
    cnt=[sum(z) for z in mat];tp=[z[i] for i,z in enumerate(mat)]
    data=dict(classes=labels,matrix=mat,correct=sum(tp),n=cnt,recall=[k/n if n else None for k,n in zip(tp,cnt)],
       macro=sum(2*k/max(1,n+sum(col)) for k,n,col in zip(tp,cnt,zip(*mat)))/4,sha=digest(f),api=0)
    write(o/'report.json',data);print(data)
def run(o,stage):
    b=o.parent;o.mkdir()
    base=b/stage;src=b/(stage+'_in');d=base/'result'
    assert read(base/'returned.json')==dict(rc='0',sha=digest(base/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert m['parent']==c['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert c['base']==read(REF/'config.json')['base'] and c['code']==read(REF/'config.json')['code']
    assert c['seed']==m['seed']==1216 and c['input']==digest(src/'manifest.json') and c['stage']==m['stage']==stage
    assert done['entry']==m['code']['worker.py']==digest(base/'worker.py') and done['batches']==[12,12,6]
    assert digest(b/'预注册.md')==c['plan']==m['plan']
    assert c['lr']==done['api']==done['steps']==m['steps']==0 and m['arms']==ARMS
    for folder,manifest in [(src,m['files']),(d,done['hashes'])]:
        for f,h in manifest.items():assert digest(folder/f)==h
    tok=Tokenizer.from_file(str(TOK))
    for t,x in zip(rows(src/'replay.jsonl'),rows(d/'replay.jsonl'),strict=True):
        verify_output(t,x,tok,192);assert t['expected']==x['tokens']
    panel,pairs=select()
    assert panel==rows(src/'plain.jsonl') and pairs==read(src/'pairs.json')
    arms,ev=cards()
    assert arms==read(src/'arms.json') and ev==read(b/(stage+'_in_evidence.json'))
    texts={};raw=[];n={};token_count={}
    for arm in ARMS:
        vs=rows(src/(arm+'.jsonl'));replies=rows(d/(arm+'.jsonl'))
        for t,v,x in zip(panel,vs,replies,strict=True):
            assert encode(t,arms[arm],tok)==v
            verify_output(v,x,tok,192)
            assert len(x['prompt'])-len(t['prompt'])==m['add_tokens'][arm]
            y=x['content']
            k=hashlib.sha256((t['id']+'|'+y).encode()).hexdigest()
            texts[k]=dict(key=k,i=t['i'],q=facts(t)[0],text=y)
            raw.append(dict(key=k,i=t['i'],name=arm,limit=len(x['tokens'])==192,n=len(x['tokens']),empty=not y.strip(),
                            outside=x['outside'],copy=bool(set(x['refs'])&{'1118','1033','2425','245'})))
        token_count[arm]=dict(input=sum(len(t['prompt']) for t in replies),output=sum(len(t['tokens']) for t in replies))
        n[arm]=len(replies)
    assert len(raw)==180
    pending=list(texts.values());random.Random(121701).shuffle(pending)
    pending.sort(key=lambda v:next(i for i,t in enumerate(panel) if v['i']==t['i']))
    for j,x in enumerate(pending,1):
        x['j']=j;add(o/'blind.jsonl',x)
    for z in raw:add(o/'links.jsonl',dict(z,j=texts[z['key']]['j']))
    summary=dict(passed=True,counts=n,replay=12,api=0,steps=0,n=len(raw),unique=len(texts),tokens=token_count,
                 blind=digest(o/'blind.jsonl'),links=digest(o/'links.jsonl'),stage=stage)
    write(o/'passed.json',summary);print(summary)
if __name__=='__main__':
    if sys.argv[2]=='diag':diag(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),sys.argv[2])
