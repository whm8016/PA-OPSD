"""Blind public decisions, exact decoding, and case-level pairwise inference on fixed predictions."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from .io import read,rows,write,sha,lines,use
from . import DIR,ROOT,SEED
from .separate import action,project
from .tree_inputs import sorted_tuple
from .read_tree import PATHS,logprob,code,encoded,order,validated
from .action_score import verify
from .transport import validate
from .panel import KINDS

SEEDS=(42,314,2026)
AMB=set("397 441 1029 1239 1246 2900 4345".split())
SYMMETRY=np.arange(27).reshape(3,3,3).transpose(0,2,1).reshape(-1)
ALLCODES=np.array([code(z) for z in PATHS])

def read_models(panel,experiments):
    ps=rows(use(panel,'samples.jsonl'))
    labels=set((x['i'],x['order'],x['arm']) for x in ps)
    assert all(t['arm']=='public' for t in ps)
    total={};stats={}
    for folder in experiments:
        z,meta,s=validated(folder)
        assert not s['smoke'] and s['panel']==sha(use(panel,'samples.jsonl')) and not set(z)&set(total)
        assert 'teacher' not in z and all(set(k)==labels for k in z.values())
        assert rows(ROOT/folder/'payload/tasks.jsonl')==ps
        total.update(z);stats.update(meta)
    return total,stats

def evaluate(code0,ok,out):
    oracle=[x!='0' for x in code0[1:]]
    flag=lambda f:any(f(x,t,y) for s in out for x,t,y in zip(s[1:],code0[1:],ok,strict=True))
    hits=[v==code0 for v in out]
    return dict(both=int(all(hits)),first=int(hits[0]),reverse=int(hits[1]),avg=sum(hits)/2,
            math=int(all(v[0]==code0[0] for v in out)),consistent=int(out[0]==out[1]),
            links=int(all(v[1:]==code0[1:] for v in out)),bothzero=int(all(v[1:]=='00' for v in out)),
            related=int(all([x!='0' for x in v[1:]]==oracle for v in out)),
            wrongfact=int(flag(lambda a,b,y:a=='1' and not y or a=='2' and y)),
            invented=int(flag(lambda a,b,y:a=='1' and b!='1')),mislink=int(flag(lambda a,b,y:a!='0' and b=='0')),
            missed=int(flag(lambda a,b,y:a=='0' and b!='0')))

def model_action(x,obs):
    y=x['correct'];i=x['i'];code0=x['code']
    states=[obs[(i,rev,'public')] for rev in (0,1)]
    direct=[order(r['greedy'],rev) for rev,r in enumerate(states)]
    allowed=np.array([project(t,y)==t for t in ALLCODES])
    assert allowed.sum()==12
    result={'raw':direct,'project':[project(v,y) for v in direct]}
    if 'log' in states[0]:
        z=np.stack([logprob(states[0]['log']),logprob(states[1]['log'])[SYMMETRY]])
        best=np.argmax(z,axis=1);v=np.where(allowed,z,-np.inf);vbest=np.argmax(v,axis=1)
        joint=v.sum(axis=0).argmax()
        result.update(map=ALLCODES[best].tolist(),constrained=ALLCODES[vbest].tolist(),
                      consensus=[str(ALLCODES[joint])]*2,tree=[order(r['tree_code'],rev) for rev,r in enumerate(states)])
        cid=np.flatnonzero(ALLCODES==code0)[0]
        extra=dict(nll=float(-z[:,cid].mean()),invalid_mass=float(np.exp(z[:,~allowed]).sum(1).mean()),
                   brier=float(((np.exp(z)-np.eye(27)[cid])**2).sum(1).mean()))
    else:extra={}
    raw=[verify(r['direct'])[0] for r in states]
    extra.update(unrestricted=int(all(raw)),raw_pass=int(all(raw) and all(v==code0 for v in direct)))
    return result,extra

def code_case(x,models,lookup):
    item={k:x[k] for k in ['i','q','qs','correct','code','cluster']+(['u','part','current'] if 'u' in x else ['group'])}
    scores={};out={};extra={}
    def keep(name,seq):
        assert name not in scores and len(seq)==2
        scores[name]=evaluate(x['code'],x['correct'],seq)
        out[name]=seq
    for k in lookup[x['q']]:
        a,b,c=[lookup[q][k] for q in x['qs']]
        baseline=action(a,[b,c],x['correct'])
        keep(k,[baseline,baseline])
        if k=='oracle':assert baseline==x['code']
    for model,observations in models.items():
        choices,extra[model]=model_action(x,observations)
        for decoder,seq in choices.items():
            keep(model if decoder=='raw' else model+'/'+decoder,seq)
    return dict(item,out=out,scores=scores,extra=extra)

def group(name):
    label,sep,mode=name.partition('/')
    return label.rsplit('_',1)[0]+sep+mode if label.rsplit('_',1)[-1].isdigit() else name
def compact(cases):
    groups=defaultdict(list)
    for k in cases[0]['scores']:groups[group(k)].append(k)
    assert all(len(g) in (1,3) for g in groups.values())
    return dict(groups)
def matrix(rows0,col='both'):
    arms=list(rows0[0]['scores'])
    return arms,np.array([[r['scores'][a][col] for a in arms] for r in rows0],dtype=float)
def paired(data,pairs,clusters,key='both',draws=5000):
    groups=compact(data);names,x=matrix(data,key)
    def col(k):return x[:,[names.index(t) for t in groups[k]]].mean(1)
    pairs=[(l,r) for l,r in pairs if l in groups and r in groups]
    if not pairs:return {}
    d=np.stack([col(l)-col(r) for l,r in pairs],axis=1)
    p=d.mean(0);deltas={'point':p}
    rng=np.random.default_rng(SEED)
    g=[np.unique([e[x] for e in data],return_inverse=True)[1] for x in ('u','cluster')]
    weights=[]
    for label,index in zip(('user','cluster'),g):
        n=int(index.max()+1)
        w=rng.multinomial(n,np.full(n,1./n),size=draws)[:,index]
        weights.append(w)
        z=(w@d)/w.sum(1)[:,None]
        deltas[label]=np.quantile(z,[.025,.975],axis=0).T
    w=weights[0]*weights[1];w=w[w.sum(1)>0]
    if len(w):deltas['two_way']=np.quantile((w@d)/w.sum(1)[:,None],[.025,.975],axis=0).T
    stack=np.array([[clusters[q] for q in r['qs']] for r in data],object)
    values=[]
    for c in np.unique(stack):
        active=(stack!=c).all(1)
        if active.any():values.append(d[active].mean(0))
    if values:
        deltas['leave_any']=np.stack([np.min(values,axis=0),np.max(values,axis=0)],axis=1)
    obj={}
    for j,(l,r) in enumerate(pairs):
        a=groups[l];b=groups[r]
        ns=max(len(a),len(b))
        if len(a)==1:a=a*ns
        if len(b)==1:b=b*ns
        assert [(x.split('/')[0].split('_')[-1]) for x in a]==[x.split('/')[0].split('_')[-1] for x in b] or len(set(a))==1 or len(set(b))==1
        diff=x[:,[names.index(t) for t in a]]-x[:,[names.index(t) for t in b]]
        obj[l+'-'+r]=dict(**{k:v[j].tolist() for k,v in deltas.items()},per_seed=diff.mean(0).tolist(),
           win=(diff>0).sum(0).tolist(),loss=(diff<0).sum(0).tolist(),win_all=int((diff>0).all(1).sum()),loss_all=int((diff<0).all(1).sum()))
    return obj

def overall(data):
    groups=compact(data)
    counts={}
    for k in data[0]['scores']:
        counts[k]={metric:sum(x['scores'][k][metric] for x in data) for metric in data[0]['scores'][k]}
        if k in data[0]['extra']:
            counts[k].update({col:sum(x['extra'][k][col] for x in data) for col in data[0]['extra'][k]})
    mean={k:{m:sum(counts[t][m] for t in v)/len(v)/len(data) for m in counts[v[0]]} for k,v in groups.items()}
    return dict(n=len(data),people=len(set(x.get('u') for x in data)),clusters=len(set(x['cluster'] for x in data)),
       current=sum(bool(e.get('current')) for e in data),groups=groups,counts=counts,means=mean)

def natural(data):
    # One pair of different people. Normalize the two evidence slots to sorted item ID.
    table=defaultdict(list);partial=defaultdict(list)
    for e in data:
        reverse=int(e['qs'][1])>int(e['qs'][2])
        truth=order(e['code'],reverse)
        out={k:[order(t,reverse) for t in v] for k,v in e['out'].items()}
        table[sorted_tuple(e)].append(dict(i=e['i'],u=e['u'],truth=truth,ok=e['correct'][::(-1 if reverse else 1)],pred=out))
        for j,k in enumerate(e['qs'][1:],start=1):
            if e['code'][j]=='0':continue
            partial[e['q'],k].append(dict(i=e['i'],u=e['u'],truth=e['code'][j],
                    pred={a:[t[j] for t in v] for a,v in e['out'].items()}))
    def index(z,which):
        pairs=[]
        for k,v in z.items():
            cp=[]
            for l,r in combinations(v,2):
                if l['u']==r['u'] or l.get('ok')!=None and l['ok']==r['ok'] or (l['truth']!=r['truth'])!=which:continue
                success={a:int(all(all(s==x['truth'] for s in x['pred'][a]) for x in (l,r))) for a in l['pred']}
                cp.append(dict(i=[l['i'],r['i']],u=[l['u'],r['u']],ok=success))
            if cp:pairs.append(dict(key=k,pairs=cp))
        if not pairs:return {'n':0}
        return dict(n=len(pairs),n_pairs=sum(len(r['pairs']) for r in pairs),users=len(set(u for r in pairs for p in r['pairs'] for u in p['u'])),
            cases=[dict(key=r['key'],ids=[p['i'] for p in r['pairs']]) for r in pairs],
            pct={m:float(np.mean([np.mean([p['ok'][m] for p in r['pairs']]) for r in pairs])) for m in pairs[0]['pairs'][0]['ok']})
    return dict(full=index(table,True),no_change=index(table,False),one_reference=index(partial,True))

def contrast():
    pairs=['live-ce','live-off','pure-live','ce-base','live-base','live-rule','live-tags','live-text','live-qwen','off-ce',
         'note-blank','note-continuation','note-live','guard-blank','guard-continuation','guard-live','guard-note',
         'continuation-live','blank-continuation','note-ce','guard-ce','replay-live','replay-note','replay-guard','replay-continuation','reset-continuation','reset-live','reset-replay',
         'slotnote-note','slotnote-slotblank','slotnote-continuation','slotnote-blank','slotnote-live','slotblank-continuation',
         'slotnote-guard','slotnote-replay','slotnote-ce','hard-ce','hard-continuation','hard-replay','hard-slotnote','hard-guard','hard-live',
         'ce-text','ce-tags','ce-rule','text-rule','tags-rule','joint-text','rule-qwen','note-rule','slotnote-rule','hard-rule']
    z=[tuple(x.split('-')) for x in pairs]
    for arm in ['base','live','off','pure','ce','note','guard','continuation','blank','replay','slotnote','slotblank','hard','reset']:
        z.extend([(arm+'/'+kind,arm) for kind in ['project','constrained','map','consensus']])
    z.extend([('live/project','ce/project'),('live/consensus','ce/consensus'),('note/project','blank/project'),('guard/project','blank/project'),('slotnote/project','slotblank/project'),('slotnote/project','note/project'),('hard/project','replay/project')])
    return z

def run(out,panel,single,*folders):
    models,stats=read_models(panel,folders)
    spec=read(use(panel,'checks.json'));assert spec['mode']=='external'
    mapping=read(use(single,'mapping.json'))
    validate(single)
    clusters={r['q']:r['cluster'] for r in rows(use(spec['source'],'math.jsonl'))}
    items=rows(use(spec['source'],'math.jsonl'))
    eq={x['equation'] for x in items if not x['held']}
    repeat={x['q'] for x in items if x['held'] and x['equation'] in eq}
    assert len(repeat)==3
    real=[x for x in rows(use(spec['source'],'samples.jsonl')) if x['part'] in ('stage','dev')]
    cases=[code_case(x,models,mapping) for x in real]
    assert len(cases)==208
    lines(out/'samples.jsonl',cases)
    for name in ('stage','dev','all'):
        data=[x for x in cases if x['part']==name or name=='all']
        report=overall(data)
        report['paired']=paired(data,contrast(),clusters)
        report['pairs_users']=natural(data)
        report['other']={k:paired(data,[('live','ce'),('live','off'),('note','blank'),('guard','blank'),('guard','continuation'),('slotnote','note'),('slotnote','slotblank'),('hard','continuation'),('hard','replay')],clusters,k)
                          for k in ('invented','wrongfact','links','math','consistent','mislink','missed')}
        write(out/(name+'.json'),report)
        sub={}
        for k,cond in [('novel_eq',lambda x:not repeat.intersection(x['qs'])),('unambiguous',lambda x:not AMB.intersection(x['qs'])),('mixed',lambda x:x['code'][1:]!='00' and '0' in x['code'][1:]),
              ('valid',lambda x:x['code'][1:]!='00'),('all_different',lambda x:x['code'][1:]=='00'),
              ('two_signs',lambda x:'1' in x['code'][1:] and '2' in x['code'][1:]),('original',lambda x:x['current']),
              ('sum',lambda x:x['code'][0]=='1'),('diff',lambda x:x['code'][0]=='2'),('allocation',lambda x:x['code'][0]=='3')]:
            arr=[x for x in data if cond(x)]
            if arr:sub[k]=overall(arr)
        write(out/(name+'_sub.json'),sub)
        print(name,len(data),{k:round(v['both'],3) for k,v in report['means'].items() if '/' not in k})
    write(out/'checks.json',dict(panel=panel,stats=stats,runs=folders,committee=single,draws=5000,seed=SEED,api=0))
