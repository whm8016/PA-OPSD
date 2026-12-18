from .pack import *
def prep(o):
    o.mkdir();b=o.parent;src=b/'fit02_in'
    m=read(src/'manifest.json');r=read(src/'math.json');j=r['row']
    sets={k:rows(src/(k+'.jsonl'))[j] for k in ['plain','generic','hot_id']}
    raw=sets['plain'];hot=sets['hot_id']
    assert r['i']==hot['i']==raw['i']==108
    lines=hot['public'][0]['content'].splitlines();assert len(lines)==7
    assert lines[0]==raw['public'][0]['content'] and lines[-1].startswith('第一步') and 'x/10' in lines[-1]
    parts=['\n'.join(lines[1:3]),*lines[3:]]
    tok=Tokenizer.from_file(str(TOK))
    for mask in range(32):
        y=encode(raw,''.join('\n'+p for j,p in enumerate(parts) if mask & 2**j),tok)
        if mask==31:assert y==hot
        if mask==0:assert y==raw
        add(o/'factor.jsonl',dict(y,mask=mask))
    add(o/'factor.jsonl',dict(sets['generic'],mask=32))
    shutil.copyfile(src/'math.json',o/'math.json')
    write(o/'manifest.json',dict(m,stage=o.name.removesuffix('_in'),replay_of=digest(src/'manifest.json'),
      extra=digest(b/'单题拆分.md'),parts=parts,limit=8,batch=8,files={f.name:digest(f) for f in o.iterdir()},
      code={'worker.py':digest(HERE/'factor_worker.py')}))
if __name__=='__main__':prep(Path(sys.argv[1]))
