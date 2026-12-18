"""Unlock the anonymous tutor reviews only after the full 86-person denominator is covered."""
from pathlib import Path
import sys,hashlib
from collections import Counter
from ..tutor_handoff.pack import rows,load,dump,digest,write
from ..tutor_patch.prepare import H
from .joint_eval import paired,ARMS

def parse(file,blind):
    labels={}
    for line in file.read_text('utf8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        key,tag,reason=line.split(maxsplit=2)
        k=int(key)
        assert k not in labels and k in blind and tag in ('E','P','U','ED','PD','UD') and len(reason)>1,(k,tag)
        labels[k]=(tag,reason)
    assert set(labels)==set(blind),sorted(set(blind)-set(labels))
    return labels

def compare(panel,arms):
    items={k:[x for x in panel if x['arm']==k] for k in arms}
    pairs={}
    keys=['error','useful','unknown','progress','direct','upper','cap','unfinished','length','correct_only','unknown_id','empty']
    totals={k:{c:sum(x[c] for x in z) for c in keys} for k,z in items.items()}
    contrasts=[('live','fixed'),('live','ce'),('live','base'),('ce','base'),('fixed','base')]
    if 'both' in arms:contrasts+=[('both',other) for other in ARMS]
    for a,b in contrasts:
        left,right=items[a],items[b]
        assert [(x['j'],x['q']) for x in left]==[(x['j'],x['q']) for x in right]
        q=[x['q'] for x in left]
        pairs[a+'-'+b]=dict(changed=sum(x['idx']!=y['idx'] for x,y in zip(left,right)),
             matrix=dict(Counter(y['tag']+'→'+x['tag'] for x,y in zip(left,right))),
             metrics={k:paired(q,[x[k]-y[k] for x,y in zip(left,right)]) for k in keys})
    return dict(totals=totals,pairs=pairs)

def run(root,src,meta,labels,out,small,arms=ARMS):
    out.mkdir()
    for k,v in load(src/'lock.json').items():assert digest(Path(k))==v
    blind={r['idx']:r for r in rows(src/'blind.jsonl')}
    tagged=parse(labels,blind)
    assert len({r['j'] for r in blind.values()})==(2 if small else 86)
    members={(x['j'],x['arm']):x for x in rows(src/'members.jsonl')}
    old={x['i']:x for x in rows(H/'verify02/cases.jsonl') if x['arm']=='joint42'}
    mapping=load(meta/'offline/mapping.json')
    outcomes=[];prior_check=[]
    for j in sorted({x['j'] for x in blind.values()}):
        for arm in arms:
            code=mapping[str(j)][arm]
            x=blind[code];y=members[j,arm]
            assert x['j']==j and old[j]['q']==y['q']
            tag,why=tagged[code]
            outcomes.append(dict(j=j,arm=arm,q=y['q'],idx=code,tag=tag,reason=why,
                error=int(tag[0]=='E'),unknown=int(tag[0]=='U'),direct=int('D' in tag),progress=int(tag[0]=='P'),useful=int(tag=='P'),upper=int(tag[0]!='P'),
                empty=y['empty'],cap=y['cap'],length=y['length'],unfinished=y['unfinished'],correct_only=y['correct_only'],unknown_id=y['unknown']))
            if arm=='base':
                s=old[j]
                assert s['t']==x['text']
                oldtag=('E' if s['e'] else 'P' if s['p'] else 'U')+('D' if s['d'] else '')
                prior_check.append(dict(j=j,idx=code,old=oldtag,now=tag))
    stats=compare(outcomes,arms)
    write(out/'records.jsonl',outcomes)
    write(out/'prior.jsonl',prior_check)
    dump(out/'results.json',dict(**stats,unique=len(tagged),n=len(prior_check),labels=digest(labels),entry=digest(Path(__file__)),
            original_discord=sum(r['old'][0]!=r['now'][0] for r in prior_check),old_error_discord=sum((r['old'][0]=='E')!=(r['now'][0]=='E') for r in prior_check)))
    print(stats['totals'])
    print(stats['pairs']['live-fixed']['metrics']['error'])
if __name__=='__main__':
    r=Path(sys.argv[1]);run(r,r/sys.argv[3],r/sys.argv[4],r/sys.argv[5],r/sys.argv[2],sys.argv[4]=='smoke')
