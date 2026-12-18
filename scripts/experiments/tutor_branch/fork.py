"""Read both conditional branch scores and free rollouts. Labels are already known."""
from .paths import *
def run(o):
    o.mkdir()
    b=o.parent
    assert read(b/'audit_probe02/passed.json')['passed']
    people=rows(b/'source01/people.jsonl')
    pairs={r['i']:r for r in rows(b/'paths01/pairs.jsonl')}
    starts=rows(b/'probe01/result/parent.jsonl')
    histories={(r['i'],r['arm']):r for r in rows(b/'paths01/labeled.jsonl')}
    parents={t['i']:v for t,v in zip(people,starts,strict=True)}
    for val in (True,False):
        seen=[]
        for r in rows(b/'probe01/result/forks.jsonl'):
            i=r['i'];t=r['model'];x=pairs[i]
            gold=histories[i,'capture02' if t=='parent' else t]
            v=parents[i] if t=='parent' and val else gold
            side=classify(v,x)
            diff=r['win_logit']-r['lose_logit']
            branch='win' if diff>0 else 'lose' if diff<0 else 'tie'
            predicted='win' if r['top']==x['win'] else 'lose' if r['top']==x['lose'] else 'other'
            row=dict(i=i,model=t,side=side,preferred=branch,top=predicted,delta=diff,
                aligned=v['tokens']==gold['tokens'],label=status(gold) if v['tokens']==gold['tokens'] else 'changed')
            seen.append(row);add(o/('matched_parent.jsonl' if val else 'original.jsonl'),row)
        print('matched_parent',val,'branch/top',Counter((r['side'],r['top']) for r in seen),
             'conditional winner by label',Counter((r['preferred'],r['label']) for r in seen))
    for i in (110,149):print(i,[(r['model'],r['side'],r['delta']) for r in seen if r['i']==i])
if __name__=='__main__':run(Path(sys.argv[1]))
