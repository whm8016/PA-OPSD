"""Can the replay signal recognize the training students' real previous mistakes?"""
from .audit import *
from collections import Counter
def run(o):
    o.mkdir();b=o.parent
    old=rows(LAST/'trial01/result/plain.jsonl')
    assert digest(LAST/'trial01/result/plain.jsonl')==read(LAST/'trial01/result/done.json')['hashes']['plain.jsonl']
    prev={t['id']:v for t,v in zip(rows(LAST/'trial01_in/panel.jsonl'),old,strict=True)}
    marks={x['i']:x for x in rows(LAST/'score01/items.jsonl') if x['arm']=='plain'}
    tab=Counter()
    for t in rows(b/'bank03/train.jsonl'):
        i=t['i'];v=prev[t['id']];item=marks[i]
        assert t['prompt']==v['prompt'] and item['text']==v['content']
        state=replay_state(t,dict(tokens=v['tokens'][:80]))
        add(o/'trace.jsonl',dict(i=i,state=state,j=item['j'],code=item['code'],actual=v['content']))
        tab[state]+=1
    print(tab);write(o/'summary.json',tab)
if __name__=='__main__':run(Path(sys.argv[1]))
