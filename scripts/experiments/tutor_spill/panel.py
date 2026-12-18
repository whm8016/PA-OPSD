"""Verify fork positions and form an anonymous two-arm panel using public inputs."""
import sys
from pathlib import Path
from collections import Counter
from ..tutor_handoff.pack import load,dump,rows,digest,write
from ..tutor_replay import joint_eval as je,math_panel as mp
from ..tutor_drift.branch import fork

ROOT=Path('outputs/pa_opsd/tutor_spill_20261216_r1')
def tripled(t):
    return any(t[i:i+k]==t[i+k:i+2*k]==t[i+2*k:i+3*k]
               for k in range(3,min(32,len(t)//3)+1) for i in range(len(t)-3*k+1))
def build(out,name):
    assert name in ('smoke','full')
    n=4 if name=='smoke' else 140
    src=ROOT/('check_'+name)
    gen=src/'generated'
    off=src/'offline'
    assert load(src/'results.json')['source']==digest(ROOT/name/'verified.json')
    assert load(off/'verified.json')['source']==digest(gen/'done.json')
    p=ROOT/'paths01'
    assert digest(p/'rows.json')==load(p/'done.json')['files']['rows.json']
    info=rows(je.G.parent/'panel01/inputs/dev.jsonl')[:n]
    report=load(p/'rows.json')[:n]
    ref=rows(gen/'base.jsonl')
    chosen={j for j,y in enumerate(info,1) if 'image_' not in y['public'][1]['content'].split('\n学情记录')[0]}
    assert len(chosen)==(2 if n==4 else 86)
    blind=rows(off/'blind.jsonl')
    mapping=load(off/'mapping.json')
    out.mkdir()
    members=[];taken=set();summary={};differences=[]
    for k,h in load(gen/'done.json').items():
        path=gen/(k+'.jsonl')
        assert digest(path)==h
        group=[]
        for j,(t,orig,r,a) in enumerate(zip(rows(path),ref,report,info,strict=True),1):
            assert j==r['j'] and t['id']==orig['id']==r['id']==a['id'] and t['prompt']==orig['prompt']
            idx=mapping[str(j)][k]
            assert blind[idx]['text']==t['content'] and blind[idx]['idx']==idx and blind[idx]['j']==j
            if j in chosen and k in ('cal','scale'):taken.add(idx)
            change=fork(orig['tokens'],t['tokens'])
            if k in ('cal','scale','live') and change!=r['arms'][k]['first']:
                differences.append(dict(j=j,k=k,expected=r['arms'][k]['first'],observed=change))
            row=dict(j=j,arm=k,idx=idx,first=change,repeat=int(tripled(t['tokens'])),**je.card(a,t))
            assert row['q']==r['q']
            members.append(row);group.append(row)
        summary[k]={m:sum(z[m] for z in group) for m in ('repeat','cap','empty','unfinished','n_tokens','correct_only')}
    chosen_rows=[z for z in blind if z['idx'] in taken]
    g={}
    for z in chosen_rows:g.setdefault(z['question'],[]).append(z['idx'])
    assert n==4 or len(g)==63
    write(out/'blind.jsonl',chosen_rows)
    write(out/'members.jsonl',members)
    dump(out/'groups.json',list(g.values()))
    dump(out/'summary.json',dict(n=n,arms=summary,mismatch=differences))
    files=[ROOT/'部署核对.md',gen/'done.json',p/'rows.json',off/'mapping.json',off/'blind.jsonl',Path(__file__),Path(je.__file__),Path(mp.__file__),*out.iterdir()]
    dump(out/'lock.json',{str(f):digest(f) for f in files})
    print(n,len(chosen_rows),len(g),'fork mismatches',len(differences))
if __name__=='__main__':
    if len(sys.argv)==3:build(ROOT/sys.argv[1],sys.argv[2])
    else:
        from .grade import evaluate
        evaluate(ROOT/sys.argv[1],ROOT/sys.argv[2],ROOT/sys.argv[3])
