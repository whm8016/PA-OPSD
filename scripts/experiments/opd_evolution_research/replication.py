"""Evaluate stability across the precommitted seeds. No extra independent observations."""
from .common import *
from .score import paired
from collections import Counter,defaultdict
def sign(x):
    return ('+' if x>0 else '-' if x<0 else '0')
def run(out,stage):
    cfg=read(use(stage,'info.json'));d=rows(use(stage,'samples.jsonl'))
    g=defaultdict(dict)
    for x in d:
        assert x['variant'] not in g[x['idx']]
        g[x['idx']][x['variant']]=x
    tags=set(cfg['complete'])
    views=[];report={}
    focus=['finished','ok','error','answer','uncertain','capped','empty']
    for u,w in [('live','fixed'),('live','ce'),('fixed','ce'),('live','origin'),('ce','origin'),
        ('fixed','origin'),('live','base'),('ce','base'),('lesson','neutral'),('lesson','continue'),
        ('lesson','live'),('continue','live'),('neutral','live')]:
        for arm in ['H','J']:
            kk=lambda a,s:(a if a in ('origin','base') else a+'_'+s)+'@'+arm
            opts=[(kk(u,s),kk(w,s)) for s in ('42','314')]
            if not all(x in tags and y in tags for x,y in opts):continue
            label=u+'-'+w+'@'+arm
            temp=[]
            for i,r in sorted(g.items()):
                head=r[opts[0][0]]
                if head['image']:continue
                entries=[]
                for x,y in opts:
                    l,h=r[x],r[y]
                    assert head['id']==l['id']==h['id'] and l['input_hash']==h['input_hash']==head['input_hash']
                    assert l['tag'] and h['tag'] and l['q']==h['q']==head['q']
                    entries.append({k:l[k]-h[k] for k in focus})
                obs=dict(contrast=label,idx=i,q=head['q'],cluster=head['cluster'],fresh=not head['old_overlap'],
                    coded=head['coded'],seed42=entries[0],seed314=entries[1],
                    **{k:(entries[0][k]+entries[1][k])*.5 for k in focus})
                temp.append(obs)
            assert len(temp)==86
            views+=temp
            report[label]={}
            for key,rows0 in [('all_text',temp),('unseen',[t for t in temp if t['fresh']]),
                             ('structured',[t for t in temp if t['coded']])]:
                s=paired(rows0,focus)
                transitions={k:dict(Counter(sign(x['seed42'][k])+sign(x['seed314'][k]) for x in rows0)) for k in focus}
                gains={f:sum(x[f] for x in rows0) for f in focus}
                report[label][key]=dict(seed_averaged_count=gains,patterns=transitions,**s)
            a=report[label]['all_text']
            print(label,round(a['mean']['finished'],3),[round(x,3) for x in a['ci95']['finished']],a['patterns']['finished'])
    assert 'live-fixed@H' in report
    lines(out/'samples.jsonl',views)
    write(out/'report.json',report)
    write(out/'info.json',dict(source=stage,n=len(views),seeds=[42,314],api=0,steps=0,
         unit='Average both seeds within each learner, then within question; cluster percentile, conditional on these two seeds.'))
