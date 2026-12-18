"""Retrieve a waiting round. Submit reviewed training offsets only for the exact raw file."""
from .plan import *
from ..skill_evolution.transfer import ssh,scp,host
import ctypes,subprocess as sp
def check(ts,raw,request,tok):
    assert request['sha']==digest(raw)
    assert {int(k) for k in request['notes']}=={t['i'] for t in ts}
    edits={x['i']:x for x in request['edits']};assert len(edits)==len(request['edits'])
    updated=[]
    for t,r in zip(ts,rows(raw),strict=True):
        verify_output(t,r,tok,80)
        if t['i'] not in edits:updated.append(t);continue
        patch=edits[t['i']];j=patch['slot'];k=patch['start'];y=r['tokens']
        assert j in [1,2] and k>0
        x=re.match(r'^小同学，之前的\[(\d+)\]你做([对错])了。',tok.decode(y[:k]))
        assert x and x[1] in facts(t)[1 if x[2]=='对' else 2]
        z=t['traces'][j];end=k+len(z['step'])
        assert end<=len(y) and tok.decode(y[k:end])==patch['target'] and '\ufffd' not in patch['target']
        assert tok.decode(y[:k])+patch['target']==tok.decode(y[:end]) and r['content'].startswith(tok.decode(y[:end]))
        g=t['traces'][0]
        assert (g['prefix']+g['step'])[:k+1]!=y[:k+1]
        assert not any(u['prefix']+u['step']==y[:end] for u in t['traces'])
        traces=list(t['traces'])
        traces[j]=dict(prefix=y[:k],step=y[k:end],target=patch['target'])
        updated.append(dict(t,traces=traces))
    return updated
def run(o,stage,op):
    b=o.parent;o.mkdir()
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow() and re.fullmatch('fit[0-9]{2}',stage)
    assert host.endswith('@10.160.17.102') and read(b/'access01/checked.json')['port']==21592
    dest=read(b/stage/'launch.json')['dest']
    assert dest=='opsd-bupt/runs/'+b.name+'/'+stage
    remote=host+':'+dest+'/result/'
    base='set -eu; cd '+dest+'; test ! -f exitcode; cd result; test ! -f third.json; '
    info=ssh(base+'sha256sum request.json refresh_round3.jsonl refresh_round2.jsonl fork.json first.json')
    files={x.split()[1]:x.split()[0] for x in info.strip().splitlines()}
    for name in ['request.json','refresh_round3.jsonl','refresh_round2.jsonl','fork.json','first.json']:
        scp(remote+name,str(o/name));assert digest(o/name)==files[name]
    m=read(b/(stage+'_in')/'manifest.json')
    assert read(o/'request.json')==dict(round=3,sha=files['refresh_round3.jsonl'])
    assert read(o/'first.json')['sha']==m['fork']['sha']
    tok=Tokenizer.from_file(str(TOK));ts=rows(b/(stage+'_in')/'train.jsonl')
    second=check(ts,o/'refresh_round2.jsonl',read(b/'review2.json'),tok)
    for t,v in zip(ts,rows(o/'refresh_round3.jsonl'),strict=True):verify_output(t,v,tok,80)
    if op=='send':
        f=b/'review3.json'
        req=read(f);assert req['round']==3
        check(second,o/'refresh_round3.jsonl',req,tok)
        name='candidate-'+digest(f)+'.json'
        scp(str(f),remote+name)
        msg=ssh(base+"echo '"+digest(f)+"  "+name+"' | sha256sum -c -; ln "+name+" third.json; sha256sum third.json")
        assert digest(f) in msg;files['third.json']=digest(f)
    else:assert op=='read'
    write(o/'receipt.json',dict(op=op,files=files))
    print(op,files)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        sys.exit(sp.run([sys.executable,'-B','-X','utf8','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW).returncode)
    run(Path(sys.argv[1]),*sys.argv[2:])
