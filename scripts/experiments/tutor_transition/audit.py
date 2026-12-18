"""Compare each response to the tokenized ordinary or privileged input. No API."""
from .pack import *
from ..tutor_claim.audit import verify_output
import hashlib
def diag(o):
    b=o.parent;o.mkdir()
    f=PRE.parent/'strict_history_pair_train420_20261210_r2/citation_targets.jsonl'
    truth={t['id']:t for t in rows(f)}
    vs=rows(b/'fit01_in/plain.jsonl')
    labels=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    mat=[[0]*5 for _ in labels]
    assert len(truth)==420 and len(vs)==24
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
    assert done['entry']==m['code']['worker.py']==digest(base/'worker.py') and done['batches']==[12,12]
    assert digest(b/'预注册.md')==c['plan']==m['plan']
    assert c['lr']==done['api']==done['steps']==m['steps']==0 and m['arms']==ARMS
    for folder,manifest in [(src,m['files']),(d,done['hashes'])]:
        for f,h in manifest.items():assert digest(folder/f)==h
    tok=Tokenizer.from_file(str(TOK))
    for t,x in zip(rows(src/'replay.jsonl'),rows(d/'replay.jsonl'),strict=True):
        verify_output(t,x,tok,192);assert t['expected']==x['tokens']
    assert digest(b/'片段编号.md')==m['supplement']
    ts=panel();out,failed=tails(b,m['plans']);assert failed==m['fallback']
    by={}
    for k in ARMS:
        rs=rows(d/(k+'.jsonl'))
        for j,(t,v,x) in enumerate(zip(ts,rows(src/(k+'.jsonl')),rs,strict=True)):
            assert v==encode(t,out[t['i']][k],tok) and v['public'][1:]==t['public'][1:]
            verify_output(v,x,tok,192)
            assert len(v['prompt'])-len(t['prompt'])==m['add_tokens'][k][j]
        by[k]=rs
    blind(o,ts,by)
if __name__=='__main__':
    if sys.argv[2]=='diag':diag(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),sys.argv[2])
