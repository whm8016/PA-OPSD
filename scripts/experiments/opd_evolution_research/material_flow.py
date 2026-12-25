"""Describe paired transitions only. No new grading or retraining."""
from collections import Counter, defaultdict
from .common import ROOT, sha, use, lines, read, rows, write
PLAN='数学材料迁移复核约定.md'
def state(x):
    assert x['finished']+x['error']<=1
    assert x['error']==(x['tag'][0] in 'BE')
    if x['error']: return 'error'
    return 'pass' if x['finished'] else 'other'

def pair(m,n):
    assert all(m[k]==n[k] for k in ('idx','q','id','cluster','old_overlap','prediction','input_hash','image','field'))
    cols=['contents','variant','why','tag','history','n_chars','size','unsupported','answer','error','finished','actual_joint']
    def collect(x):
        return dict(state=state(x),**{k:x[k] for k in cols})
    return dict(idx=m['idx'],sample=m['idx']+1,q=m['q'],cluster=m['cluster'],field=m['field'],fresh=not m['old_overlap'],
         arm=m['model'],M=collect(m),N=collect(n),flow=state(n)+'>'+state(m),refs=str(int(n['history']))+str(int(m['history'])),
         d_error=m['error']-n['error'],d_pass=m['finished']-n['finished'],
         d_length=m['size']-n['size'],d_joint=m['actual_joint']-n['actual_joint'])
def aggregate(v):
    return dict(n=len(v),q=len({x['q'] for x in v}),flows=Counter(x['flow'] for x in v),
        net=sum(x['d_error'] for x in v),length=sum(x['d_length'] for x in v),
        gains=sum(x['d_pass']>0 for x in v),loss=sum(x['d_pass']<0 for x in v),
        harm=sum(x['d_error']>0 for x in v),repair=sum(x['d_error']<0 for x in v))
def run(out,claims,attribution):
    data=rows(use(claims,'samples.jsonl'));counts=read(use(attribution,'effects.json'))
    panel=defaultdict(dict)
    for t in data:
        if not t['image']:
            p=panel[t['variant']]
            assert t['idx'] not in p
            p[t['idx']]=t
    output=[];reports={};together={}
    for f in 'HJ':
        for arm in ('fixed','live'):
            matched=defaultdict(list)
            for seed in ('42','314'):
                a=arm+'_'+seed+'@'+f;b='n'+a
                assert len(panel[a])==86 and set(panel[a])==set(panel[b])
                v=[pair(panel[a][i],panel[b][i]) for i in sorted(panel[a])]
                k=arm+'-n'+arm+'@'+f+'_'+seed
                r={'text':aggregate(v),'fresh':aggregate([x for x in v if x['fresh']])}
                assert r['fresh']['n']==47
                for s in ('text','fresh'):
                    c=counts[k][s];p=r[s]
                    assert (p['harm'],p['repair'])==(c['increase']['error'],c['decrease']['error'])
                    assert (p['gains'],p['loss'])==(c['increase']['finished'],c['decrease']['finished'])
                for h in ('00','01','10','11'):
                    r[h]=aggregate([x for x in v if x['refs']==h])
                assert sum(r[h]['n'] for h in ('00','01','10','11'))==86
                reports[a]=r
                for x in v:matched[x['idx']].append(x)
                output.extend(v)
                print(a,r['text'],r['fresh']['net'])
            joint=[]
            for i,(x,y) in matched.items():
                assert x['q']==y['q'] and x['fresh']==y['fresh']
                if x['d_error']==y['d_error']!=0:
                    joint.append(dict(sample=i+1,q=x['q'],fresh=x['fresh'],change=x['d_error'],
                          pair=[x['flow'],y['flow']]))
            together[arm+'@'+f]=joint;print(joint)
    assert len(output)==688
    lines(out/'samples.jsonl',output)
    write(out/'report.json',dict(panels=reports,together=together,source=claims,reference=attribution,api=0,steps=0,plan=sha(ROOT/PLAN)))
