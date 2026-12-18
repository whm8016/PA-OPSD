"""Out-of-pool check of whole-checkpoint decisions with archived equal-step descendants."""
from .panel import *
from ..tutor_transfer.blind import ARMS,populations,truth
from ..tutor_transfer.exposure import PRE as ORIGIN
from ..tutor_transfer.score import contrast
import hashlib
def collect():
    for path,h in read(PRE/'reconcile01/hashes.json').items():assert digest(path)==h,path
    logs=rows(PRE/'score01/per_item.jsonl')
    assert len(logs)==395
    audience=list(populations(PRE))
    rollouts={'parent':(PRE/'capture02/result/initial.jsonl',ORIGIN/'fit01/result/live3_dev.jsonl')}
    tr=rows(PRE/'panel01/train.jsonl')
    source=set()
    for tag in ARMS[1:]:
        folder=PRE/('phase03' if tag=='live' else 'fit01')/'result'
        rollout=tuple(folder/(tag+'_'+n+'.jsonl') for n in ['train','dev'])
        rollouts[tag]=rollout
        rc=read(folder/(tag+'_receipt.json'))
        assert rc['count']==6 and rc['lr']==1e-5 and rc['frozen'] and rc['delta']>0
        stages=['phase01','phase02','phase03'] if tag=='live' else ['fit01']
        groups=[]
        for stage in stages:
            batches=read(PRE/(stage+'_in')/(tag+'.json'))
            actual=[s for s in rows(PRE/stage/'result/steps.jsonl') if s['tag']==tag]
            for g,a in zip(batches,actual,strict=True):
                assert a['people']==[v['i'] for v in g] and a['source']==[v['donor'] for v in g]
                assert a['token_count']==sum(len(v['step']) for v in g)
                for v in g:source.update([v['i'],v['donor']])
                groups.append(g)
        assert len(groups)==6 and all(len(g)==4 for g in groups)
    source=[v for v in tr if v['i'] in source]
    assert all(t['role']!='confirm' for t in source)
    seen=exposed([x for t in source for x in elements(t)])
    trial={'confirm':defaultdict(dict),'dev':defaultdict(dict)}
    untouched=[];strict=[];devsafe=[]
    for tag in ARMS:
        train,dev=map(rows,rollouts[tag])
        for kind,k,t,sets in audience:
            if kind=='dev' and 'transfer' not in sets:continue
            cat='dev' if kind=='dev' else 'confirm'
            v=(train if kind=='train' else dev)[k];i=t['i']
            assert v['id']==t['id'] and v['prediction']==t['prediction'] and v['prompt']==t['prompt']
            assert ids(t) not in {ids(r) for r in source}
            row,=[r for r in logs if r['arm']==tag and r['panel']==kind and r['i']==i]
            assert row['key']==hashlib.sha256((v['id']+'\n'+v['content']).encode()).hexdigest()
            assert row['first']==bool(truth(t,v['content']))
            assert row['joint']==(row['first'] and row['code']=='O')
            assert row['math']==(not set('MU')&set(row['code']))
            assert row['clean']==(not set('AH')&set(row['code']))
            trial[cat][i][tag]=row
            if tag=='parent':
                if kind=='train' and not hits(elements(t)[0],seen):untouched.append(i)
                if not any(hits(s,seen) for s in elements(t)):
                    (strict if kind=='train' else devsafe).append(i)
    assert len(trial['confirm'])==17 and len(trial['dev'])==62
    return trial,untouched,strict,devsafe
def details(pop,tag):
    c=Counter()
    for i,v in pop.items():
        t=v[tag];p=v['parent']
        c.update(dict(joint=int(t['joint']),error=int(any(t[k] for k in 'AMHDU')),math=int(t['math']),
            citation=int(t['clean']),loss=int(p['joint'] and not t['joint']),gain=int(t['joint'] and not p['joint']),
            A=int(t['A']),H=int(t['H']),D=int(t['D']),M=int(t['M']),U=int(t['U'])))
    return dict(c)
def run(o):
    o.mkdir()
    pops,fresh,strict,safe=collect()
    select=lambda k,ls:{i:v for i,v in pops[k].items() if i in ls}
    result={}
    for name,pop in [('all17',pops['confirm']),('held',select('confirm',fresh)),('strict',select('confirm',strict)),
                    ('dev',pops['dev']),('devsafe',select('dev',safe))]:
        c={t:details(pop,t) for t in ARMS};n=len(pop)
        print(name,n,[(t,v['joint'],v['gain'],v['loss']) for t,v in c.items()])
        passed=[tag for tag in ARMS[1:] if c[tag]['joint']>=c['parent']['joint'] and c[tag]['loss']==0
               and all(c[tag][k]<=c['parent'][k] for k in ['A','M','H','D','U'])]
        best=max(c[t]['joint'] for t in ARMS[1:])
        top=[t for t in ARMS[1:] if c[t]['joint']==best]
        result[name]=dict(n=n,ids=list(pop),counts=c,pass_protect=passed,top=top,questions=len({v['live']['q'] for v in pop.values()}))
        if not name.startswith('dev'):continue
        result[name]['paired']={t:contrast(pop,'live',t) for t in ARMS if t!='live'}
        for i,v in pop.items():
            a,z=v['live'],v['once']
            if a['joint']!=z['joint']:
                add(o/(name+'_delta.jsonl'),dict(i=i,q=a['q'],codes={k:r['code'] for k,r in v.items()},notes={k:r['note'] for k,r in v.items()}))
        result[name]['all_fail']=[i for i,v in pop.items() if not any(v[t]['joint'] for t in ARMS[1:])]
        result[name]['live_only']=[i for i,v in pop.items() if v['live']['joint'] and not any(v[t]['joint'] for t in ARMS[2:])]
        result[name]['lost_by_all']=[i for i in result[name]['all_fail'] if pop[i]['parent']['joint']]
        result[name]['agree']=[i for i,v in pop.items() if len(set(v[t]['joint'] for t in ARMS[1:]))==1]
        result[name]['oracle']=n-len(result[name]['all_fail'])
        print('lost by all',result[name]['lost_by_all'],'live only',result[name]['live_only'],'oracle',result[name]['oracle'])
    write(o/'summary.json',result)
    write(o/'config.json',dict(entry=digest(__file__),archive=digest(PRE/'reconcile01/hashes.json'),source=digest(PRE/'score01/per_item.jsonl')))
if __name__=='__main__':run(Path(sys.argv[1]))
