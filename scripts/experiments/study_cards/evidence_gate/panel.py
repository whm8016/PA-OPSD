"""Counterfactual training set. All neutral text is identical across arms."""
from ..time_binding.pack import *
from ..time_binding.pack import BASE as TB
from ..citation_value.panel import BASE as CV,VIEWS
from ..math_weight.pack import verify
BASE=CV.parent/'evidence_gate_20261216_r1'
ARMS=['plain','paired']
NEUTRAL='小同学，我们先看题目'
def strip(x,tok,blank):
    cur,h,tail=split(x)
    msg="当前题\n"+cur+"\n学情记录\n"+json.dumps(blank,ensure_ascii=False)+"\n预测诊断："+tail
    pub=[x['public'][0],dict(x['public'][1],content=msg)]
    return dict(id=x['id'],public=pub,prompt=prompt(tok,pub),q=q(cur),tokens=tok.encode(NEUTRAL).ids)
def choose(x,arm):
    a,b=x['options'][:2]
    echo=[dict(t,tokens=x['options'][2]['tokens']) for t in [a,b]]
    return [a,b]+(echo if arm=='plain' else x['options'][2:])
def run(out):
    out.mkdir()
    orig=TB/'panel01';views=CV/'probe_panel01'
    m=load(orig/'manifest.json');v=load(views/'manifest.json')
    assert sha(orig/'manifest.json')==load(TB/'audit_fit01/verified.json')['panel']
    assert sha(views/'manifest.json')==verify(CV/'probe02/result')['inputs']
    assert sha(PACK/'train.jsonl')==m['sources'][0] and sha(views/'mapping.jsonl')==v['mapping']
    for p,c in [(orig,m),(views,v)]:
        for n,h in c['files'].items():assert sha(p/n)==h
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    alltrain=read(PACK/'train.jsonl')
    empties=[split(x)[1] for x in alltrain if not split(x)[1][H]]
    assert len(empties)==17 and all(g==empties[0] for g in empties)
    blank=empties[0]
    train=read(orig/'train.jsonl');dev=read(orig/'dev.jsonl')
    assert len({x['id'].split('||')[0] for x in alltrain+dev})==560
    assert not {q(split(x)[0]) for x in alltrain}&{q(split(x)[0]) for x in dev}
    for x in train:
        old=x['options'][:2]
        clean=[]
        for z in old:
            assert z['strict'] and facts(z)[1]=={z['right']} and z['id']==x['id']==alltrain[z['j']]['id']
            assert z['prompt']==prompt(tok,z['public'])
            clean.append({k:z[k] for k in ['id','q','prompt','public','right','near','tokens']})
        ab=[strip(t,tok,blank) for t in old]
        assert ab[0]==ab[1] and not split(ab[0])[1][H]
        x['options']=clean+ab
        for i,(a,b) in enumerate(zip(choose(x,'plain'),choose(x,'paired'),strict=True)):
            assert a['tokens']==b['tokens'] and (a['prompt']==b['prompt'])==(i<2)
            assert split(a)[::2]==split(b)[::2] and a['public'][0]==b['public'][0]
            assert a['tokens'][:3]==[30709,101181,3837] and a['tokens'][3] in [97639,105189,101056]
    assert len(train)==42 and len(dev)==140
    for key in VIEWS:
        rows=read(views/(key+'.jsonl'))
        for z,x in zip(rows,dev,strict=True):
            assert z['id']==x['id'] and z['prediction']==x['prediction'] and z['prompt']==prompt(tok,z['public'])
            assert split(z)[1]==(blank if key.startswith('empty') else split(x)[1])
        write(out/(key+'.jsonl'),rows)
        assert sha(out/(key+'.jsonl'))==v['files'][key+'.jsonl']
    write(out/'train.jsonl',train);write(out/'dev.jsonl',dev)
    assert sha(out/'dev.jsonl')==m['files']['dev.jsonl']
    num=sum(len(z['tokens'])-3 for x in train for z in x['options'])
    save(out/'manifest.json',dict(code=sha(Path(__file__)),seed=1216,lr=1e-5,views=VIEWS,arms=ARMS,
        plan=sha(BASE/'预案.md'),files={p.name:sha(p) for p in out.iterdir()},total=num,
        source=sha(orig/'manifest.json'),probe=sha(views/'manifest.json'),train=sha(PACK/'train.jsonl')))
    print(len(train),len(set(x['q'] for x in train)),num,len(dev))
if __name__=='__main__':run(BASE/sys.argv[1])
