"""Secondary outcomes, including literal traces independent of reader opinions."""
from .score import *
from collections import Counter
def run(o):
    o.mkdir();b=o.parent
    docs=rows(b/'score01/items.jsonl')
    by={(v['i'],v['arm']):v for v in docs}
    ts=rows(b/'trial01_in/panel.jsonl')
    ns={(t['i'],t['tag']):t['text'] for t in rows(b/'trial01/result/notes.jsonl')}
    pairings=[('both','split'),('both','past'),('now','split'),('plain','split')]
    outcome={}
    for t in ts:
        i=t['i']
        for k in ARMS:
            x=by[i,k];x['literal']='当时你' in x['text']
            x['loose']=x['ok'] or x['code']=='A'
            x['hedge']=x['ok'] or (x['code']=='A' and ('可能' in x['text'] or '我们' in x['text'] or '当时的思路' in x['text']))
        label='['+str(t['current'])+']'
        add(o/'notes.jsonl',dict(i=i,repeat=label in str(split(t)[1][H]),past_full=label in ns[i,'past_all'],past_only=label in ns[i,'past_only'],now_full=any('['+q(w)+']' in ns[i,'now_all'] for w in split(t)[1][H] if q(w)!=str(t['current']))))
    for part,people in [('all',ts),('screen',ts[:24]),('confirm',ts[24:]),('unseen',[x for x in ts if not x['fit_seen']])]:
        ids=[t['i'] for t in people]
        outcomes={}
        for f in ['history','math','assume','ok','literal','template','loose','hedge']:
            sets={k:{i for i in ids if by[i,k][f]} for k in ARMS}
            pairs={}
            for k,m in pairings:
                gone=sorted(sets[k]-sets[m]);emerge=sorted(sets[m]-sets[k])
                pairs[k+'-'+m]=dict(removed=gone,added=emerge,exact=exact(len(gone),len(emerge)))
            outcomes[f]=dict(totals={k:len(v) for k,v in sets.items()},paired=pairs)
        outcome[part]=outcomes
    improves=outcome['all']['history']['paired']['both-split']['removed']
    fix=Counter(by[i,'split']['code'] for i in improves)
    z=rows(o/'notes.jsonl')
    totals={k:sum(r[k] for r in z if not r['repeat']) for k in ('past_full','past_only','now_full')}
    write(o/'results.json',dict(analysis=outcome,remaining=fix,note_mentions=totals))
    print(fix,totals)
    for k,d in outcome['all'].items():print(k,list(d['totals'].values()))
if __name__=='__main__':run(Path(sys.argv[1]))
