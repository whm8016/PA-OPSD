from .pack import *
from ..time_binding.pack import H,q,date,split
from ..harness.cross import unpack
import json
VIEWS=['visible2','visible7','empty2','empty7']
def transform(x,num,empty,blank,tok):
    cur,c,tail=split(x)
    old=q(cur)
    assert cur.startswith('['+old+']')
    lead=('['+num+']'+cur[len(old)+2:]).replace('question_'+old+'-image_', 'question_'+num+'-image_')
    assert lead.replace(num,old)==cur and lead.count(num)==cur.count(old)
    card=blank if empty else c
    msg="当前题\n"+lead+"\n学情记录\n"+json.dumps(card,ensure_ascii=False)+"\n预测诊断："+tail
    pub=[x['public'][0],dict(x['public'][1],content=msg)]
    z=dict(id=x['id'],prediction=x['prediction'],public=pub,prompt=prompt(tok,pub))
    assert split(z)==(lead,card,tail) and facts(z)[0]==num
    return z
def run(out):
    out.mkdir()
    dev=read(TB/'full_panel01/dev.jsonl')
    assert sha(TB/'full_panel01/dev.jsonl')==load(TB/'full_panel01/manifest.json')['files']['dev.jsonl']
    raw=BASE.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl'
    excluded={};rng=random.Random(1216)
    for x,p in zip(dev,read(raw),strict=True):
        cur,hist=unpack(p)
        assert x['id']==p['sample_id'] and cur==split(x)[0] and len(hist)==199
        excluded.setdefault(q(cur),set()).update(q(h) for h in hist+[cur])
    assert len(excluded)==92
    used=set();numbers={}
    for k in sorted(excluded):
        choices=[i for i in range(100,1000) if i not in used and all(str(i*10+d) not in excluded[k] for d in [1,2,3,6,7,8])]
        stem=rng.choice(choices);numbers[k]=str(stem);used.add(stem)
    blank=[split(x)[1] for x in dev if not split(x)[1][H]]
    assert len(blank)==4 and all(v==blank[0] for v in blank)
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    panel={k:[] for k in VIEWS}
    rows=[]
    for i,x in enumerate(dev):
        cur,c,_=split(x);k=q(cur);a=numbers[k]
        assert x['prompt']==prompt(tok,x['public'])
        assert transform(x,k,False,blank[0],tok)['public']==x['public']
        for v in VIEWS:panel[v].append(transform(x,a+v[-1],v.startswith('empty'),blank[0],tok))
        for u,v in zip(VIEWS[::2],VIEWS[1::2]):
            diff=[(j,h,l) for j,(h,l) in enumerate(zip(panel[u][-1]['prompt'],panel[v][-1]['prompt'],strict=True)) if h!=l]
            assert len(diff)==cur.count(k) and all(h==tok.encode('2').ids[0] and l==tok.encode('7').ids[0] for j,h,l in diff)
        rows.append(dict(id=x['id'],number=i+1,q=k,stem=a,image='image_' in cur,already_empty=not c[H],occurrences=len(diff)))
    write(out/'mapping.jsonl',rows)
    for v,g in panel.items():write(out/(v+'.jsonl'),g)
    fixed=load(TB/'full_panel01/manifest.json')['models']['fixed']
    parent=load(TB/'probe_panel01/manifest.json')['models']['uniform']
    save(out/'manifest.json',dict(code=sha(Path(__file__)),seed=1216,lr=0,plan=sha(BASE/'空卡实验.md'),views=VIEWS,
        raw=sha(raw),mapping=sha(out/'mapping.jsonl'),models=dict(uniform=parent,fixed=fixed),
        files={v+'.jsonl':sha(out/(v+'.jsonl')) for v in VIEWS}))
    print(len(rows),len(used))
if __name__=='__main__':run(BASE/sys.argv[1])
