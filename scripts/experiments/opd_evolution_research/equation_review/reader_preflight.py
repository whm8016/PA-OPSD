from .tutor import *
def run(out):
    src=originals()
    engine=isolate(out/'reader.tar')
    assert read(PARENT/'generate/config.json')['adapter_sha256']==START
    tok=Tokenizer.from_file(str(TOK))
    review={t['u']:t for t in rows(use('panel01','ext.jsonl')) if t['i']<0 and t['partition']=='dev'}
    roles={x['q']:x for x in rows(use('roles02','samples.jsonl'))}
    proof=[]
    for u,(x,y) in src.items():
        if u in review:
            q=review[u]['q']
            z=roles[q]
            w=talk(x['public'],z['role'],'x+1=0')
            assert w[0]==x['public'][0] and w[-1]['content'].startswith(x['public'][-1]['content'][:-len(ENDING)])
            assert w[-1]['content'].endswith(ENDING)
            assert len(prompt(tok,w))+192<=32768 and 'x+1=0' in w[-1]['content']
        proof.append(dict(u=u,match=prompt(tok,x['public'])==y['prompt'],n=len(y['prompt']),covered=u in review))
    lines(out/'samples.jsonl',proof)
    import tarfile
    with tarfile.open(out/'reader.tar') as f:
        assert not any(t.name.startswith('inputs/') for t in f)
    compile((DIR/'tutor_gpu.py').read_text('utf8'),'tutor_gpu','exec')
    v=dict(engine=sha(out/'reader.tar'),files=len(engine),source=sha(BUNDLE),
         matches=sum(z['match'] for z in proof),max=max(z['n'] for z in proof),
         n=len(review),questions=len({x['q'] for x in review.values()}),
         clusters=len({x['cluster'] for x in review.values()}),plan=sha(ROOT/PLAN),api=0)
    write(out/'verified.json',v);print(v)
