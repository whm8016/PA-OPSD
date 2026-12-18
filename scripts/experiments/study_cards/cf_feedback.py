"""Apply student-draft contrast to the archived 188-example feedback protocol."""
from pathlib import Path
import cf_math as math
from cf_train import records,public,PIN,SELECT,teacher
from cf_public import prompt,b,ROOT,ids,generate,devset,init
from cf_train import data,write

def run(args):
    out=Path(args.name);out.mkdir()
    assert args.limit==96
    m,tok,rev=init()
    tr=records(tok)
    raw=b.packet_rows(ROOT/'packet','train')
    for r,x in zip(tr,data.read_jsonl(Path('train.jsonl')),strict=True):
        if x['source']=='real':msg=public(raw[x['index']],x['k'])
        else:msg=prompt(x['now'],x['old'],x['prediction'],raw[0]['public'][0],x['count'])
        assert ids(tok,msg)==r['p'] and r['g']==ids(tok,teacher(msg,x['ref']))
        r['chat']=msg
    test=devset()
    assert len(test)==140 and len(tr)==188
    assert not {r['id'].split('||')[0] for r in tr}&{r['id'].split('||')[0] for r in test}
    if args.smoke:
        tr=tr[:8]
        test=[r for tag in [True,False] for r in [x for x in test if bool(x['selected'])==tag][:2]]
    data.write_json(out/'config.json',dict(base=rev,train=PIN,selector=SELECT,dev=b.DEV,args=vars(args),init=42,
        ids=[x['id'] for x in tr],limit=192,params=sum(p.numel() for p in m.parameters() if p.requires_grad),
        source={s:data.digest(Path(s+'.py')) for s in ('cf_math','cf_regret','cf_feedback','cf_train','cf_public')}))
    for r in tr:write(out/'inputs.jsonl',r)
    math.optimize(m,tok,tr,out,args,teacher)
    (out/'generate').mkdir()
    generate(m,tok,test,out/'generate/responses.jsonl')
if __name__=='__main__':run(math.parser().parse_args())
