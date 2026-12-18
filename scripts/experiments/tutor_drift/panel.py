"""Lock five authenticated arms before inspecting the blinded mathematics panel."""
from pathlib import Path
from collections import Counter
import sys
from ..tutor_replay import joint_eval as je, math_panel as mp
from ..tutor_handoff.pack import G,load,dump,digest,write,rows
from ..tutor_patch.prepare import H

ARMS=je.ARMS+('both',)
def build(root,name,out):
    out.mkdir()
    src=root/('check_full03' if name=='full' else 'check_smoke03')
    assert load(src/'results.json')['source']==digest(root/name/'verified.json')
    a=root.parent/'tutor_replay_20261216_r1'
    n=4 if name=='smoke' else 140
    assert name in ('smoke','full')
    gen=src/'generated'
    lock=load(gen/'done.json')
    assert set(lock)==set(ARMS) and load(src/'offline/verified.json')['source']==digest(gen/'done.json')
    info=rows(G.parent/'panel01/inputs/dev.jsonl')[:n]
    old=rows(G/'generate/responses.jsonl')[:n]
    local=rows(a/'input01/dev.jsonl')
    v=load(root/name/'verified.json')
    assert digest(root/name/'both.jsonl')==v['hashes']['both.jsonl']
    members=[];obs=[];stats={}
    ix={x['j']:i for i,x in enumerate(local)}
    conf=load(a/'formal/receipt.json')
    for arm in ARMS:
        f=gen/f'{arm}.jsonl'
        assert digest(f)==lock[arm]
        arr=rows(f)
        assert len(arr)==n
        if arm=='base':assert arr==old
        elif arm=='both':assert arr==rows(root/name/'both.jsonl')
        else:assert arr==rows(a/'formal'/f.name)[:n]
        if arm!='base':
            key=f'1216_{arm}.json'
            assert digest(a/'formal'/key)==conf['hashes'][key]
            rec=load(a/'formal'/key)['epochs'][-1]['dev']
        else:rec=load(a/'formal/1216_live.json')['dev0']
        for j,(x,o,y) in enumerate(zip(arr,old,info,strict=True),1):
            assert o['prompt']==x['prompt'] and o['id']==x['id']==y['id'] and x['prediction']==y['prediction']
            members.append(dict(j=j,arm=arm,unchanged=int(o['tokens']==x['tokens']),same_text=int(o['content']==x['content']),
                common=je.diverge(o['tokens'],x['tokens']),**je.card(y,x)))
            if j in ix:
                i=ix[j]
                obs.append(dict(j=j,arm=arm,q=local[i]['q'],**je.exposure(local[i],o['tokens'],x['tokens'],rec['top'][i])))
        data=[r for r in obs if r['arm']==arm]
        stats[arm]=dict(count=len(data),path=dict(Counter(r['where'] for r in data)),
            entry=sum(r['exact_fix'] for r in data),whole=sum(r['whole_fix'] for r in data),
            total={k:sum(x[k] for x in members if x['arm']==arm) for k in ('same_text','unchanged','empty','cap','n_tokens','length','unfinished','cites','unknown','correct_only')})
    refs={x['i'] for x in rows(H/'verify02/cases.jsonl') if x['arm']=='joint42'}
    blind=rows(src/'offline/blind.jsonl')
    chosen={j for j,y in enumerate(info,1) if 'image_' not in y['public'][1]['content'].split('\n学情记录')[0]}
    assert chosen=={j for j in refs if j<=n}
    selected=[x for x in blind if x['j'] in chosen]
    assert len(chosen)==(2 if n==4 else 86)
    mapping=load(src/'offline/mapping.json')
    for r in members:
        entry=blind[mapping[str(r['j'])][r['arm']]]
        assert entry['j']==r['j'] and len(entry['text'])==r['length']
    groups={}
    for x in selected:groups.setdefault(x['question'],[]).append(x['idx'])
    assert n==4 or len(groups)==63
    write(out/'members.jsonl',members);write(out/'exposure.jsonl',obs);dump(out/'public.json',stats)
    write(out/'blind.jsonl',selected)
    dump(out/'groups.json',list(groups.values()))
    parts=[gen/'done.json',src/'offline/mapping.json',src/'offline/blind.jsonl',a/'formal/receipt.json',
        a/'7B核验约定.md',root/'等权追加约定.md',root/name/'verified.json',out/'members.jsonl',out/'groups.json',out/'blind.jsonl',
        Path(je.__file__),Path(mp.__file__),Path(__file__)]
    dump(out/'lock.json',{str(k):digest(k) for k in parts})
    print(n,len(chosen),len(selected),len(groups))

if __name__=='__main__':
    root=Path(sys.argv[1]);out=root/sys.argv[2];name=sys.argv[3]
    if len(sys.argv)==4:build(root,name,out)
    else:mp.run(root,root/sys.argv[4],root/('check_full03' if name=='full' else 'check_smoke03'),root/sys.argv[5],out,name=='smoke',ARMS)
