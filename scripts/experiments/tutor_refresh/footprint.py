"""Identify exactly what changed after the common fourth step; preserve all paired outputs."""
from .explain import *
def run(o):
    b=o.parent;o.mkdir()
    tok=Tokenizer.from_file(str(TOK))
    d=b/'fit01/result';g=rows(d/'grad.jsonl');ts=rows(d/'actual.jsonl')
    assert read(b/'check_fit01/passed.json')['passed'] and read(d/'fork.json')==read(d/'restored.json')
    def index(data):
        return {(x['tag'],x['step'],x['i']):x for x in data}
    a=index(ts);logs=index(g);changed=[]
    for (arm,k,i),x in a.items():
        if arm!='once':continue
        u=a['refresh',k,i]
        for j,(z,w) in enumerate(zip(x['traces'],u['traces'],strict=True)):
            if z!=w:changed.append([k,i,j])
        if k==5 and i!=404:
            assert dict(logs[arm,k,i],tag='refresh')==logs['refresh',k,i]
    assert changed==[[5,404,2]]
    log=logs['refresh',5,404];v=logs['once',5,404]
    assert log['nll'][:2]==v['nll'][:2]
    t=a['refresh',5,404]['traces'][2]
    strength=math.sqrt(sum(x*x for x in log['grad'][2]))
    assert strength>0 and log['shift']==0
    by={(x['i'],x['arm']):x for x in rows(b/'score01/items.jsonl')}
    out={}
    for part in ('train','dev','extra'):
        changed_text=[];same=[];gain=[];loss=[];diff_token=[]
        for p,x,y in zip(rows(b/'fit01_in'/(part+'.jsonl')),rows(d/f'once_{part}.jsonl'),rows(d/f'refresh_{part}.jsonl'),strict=True):
            i=p['i']
            assert x['id']==y['id']==p['id'] and x['prompt']==y['prompt']==p['prompt']
            if x['content']!=y['content']:changed_text.append(i)
            else:same.append(i)
            j=common(x['tokens'],y['tokens'])
            if x['tokens']!=y['tokens']:diff_token.append(i)
            before,after=[by[i,u] for u in ('once','refresh')]
            if before['ok'] and not after['ok']:loss.append(i)
            if not before['ok'] and after['ok']:gain.append(i)
            add(o/'paired.jsonl',dict(i=i,part=part,different=x['content']!=y['content'],shared=j,
                before=x['content'],after=y['content'],code=[before['code'],after['code']]))
            if i==404:
                assert x['tokens']==y['tokens']
                seq=t['prefix']+t['step'];start=len(t['prefix'])
                q=common(seq,y['tokens'])
                assert start<q<len(seq)
                effect=dict(student=i,slot=changed,weight=log['scale']*4,direct_grad=strength,
                    first_target_gradient=log['grad'][2][-len(t['step'])],start=start,common_target=q-start,
                    first_diff=q,old=tok.decode(seq[q:]),actual=tok.decode(y['tokens'][q:q+6]),
                    same_text=x['content'],same_prefix=tok.decode(seq[:q]),nll_before=[v['nll'],log['nll']])
        out[part]=dict(changed=changed_text,same=same,gain=gain,loss=loss,token_mismatch=diff_token)
    print(effect);print(out['train'])
    write(o/'report.json',dict(target=effect,paired=out))
if __name__=='__main__':run(Path(sys.argv[1]))
