"""Feed different evidence to the exact same frozen checkpoints. Repeated input always uses the same output."""
from collections import Counter
from .io import read,rows,lines,use,sha,write
from .assess import read_models,code_case,evaluate,overall,paired,group
from .new_pairs import ARMS,PLAN
from . import ROOT,SEED

MEASURES=['used','both','mislink','wrongfact','missed','used_match','math','proof']
def scores(x,seq):
    truth=x['code']
    z=evaluate(truth,x['correct'],seq)
    opportunity='1' in truth[1:] and '2' in truth[1:]
    z['used']=int(opportunity and z['both'])
    z['used_match']=int(opportunity and z['links'])
    z['available']=int(opportunity)
    z['proof']=int(any(val=='1' and all(y[j]=='1' for y in seq) for j,val in enumerate(truth) if j>0))
    return {k:z[k] for k in MEASURES+['available']}

def comparisons(groups):
    pairs=[]
    for k in groups:
        if k.startswith('dual.') and k[5:].split('/')[0] in ('live','ce','off','note','slotnote','guard','hard','rule','tags','base','pure','slotblank','continuation','blank','replay','reset'):
            for a in ['original','variety','rule']:
                pairs.append((k,a+k[4:]))
    for decoder in ('','/project'):
        for a,b in [('live','ce'),('live','off'),('note','blank'),('note','continuation'),('slotnote','slotblank'),
                    ('slotnote','note'),('slotnote','continuation'),('hard','slotnote'),('guard','blank')]:
            pairs.append(('dual.'+a+decoder,'dual.'+b+decoder))
    return pairs

def assemble(base,cases,assign,models,mapping):
    raw=set(models)
    repeats=Counter();disagreements=Counter()
    merged=[];replayed={v['i']:code_case(v,models,mapping) for v in cases}
    for x in base:
        settings=assign[x['i']]
        tasks=settings['tasks']
        report={};outputs={};contracts={}
        for kind in ARMS:
            e=replayed[tasks[kind]] if tasks else x
            if tasks and kind=='original':
                assert all(e[k]==x[k] for k in ('q','qs','code','correct','u','part','current','cluster'))
                for name in raw:
                    repeats[name]+=1
                    disagreements[name]+=int(x['out'][name]!=e['out'][name])
            contracts[kind]=dict(qs=e['qs'],code=e['code'],ok=e['correct'])
            assert bool(e['qs']!=x['qs'])==settings['changed'][kind]
            for name,v in e['out'].items():
                if name not in mapping[x['q']] and name not in raw and not(name.endswith('/project') and name.split('/')[0] in raw):continue
                key=kind+'.'+name
                outputs[key]=v;report[key]=scores(e,v)
        assert all(m in x['out'] for m in raw)
        assert {int(a['available']) for k,a in report.items() if k.startswith('dual.')}=={report['dual.rule']['available']}
        q=list(x['qs'])
        for a in contracts.values():q.extend(a['qs'][1:])
        merged.append(dict(i=x['i'],u=x['u'],part=x['part'],cluster=x['cluster'],q=x['q'],current=x['current'],
                    qs=q,selected=contracts,changed=settings['changed'],scores=report,out=outputs,extra={}))
    return merged,dict(recalculated=dict(repeats),changed=dict(disagreements))

def run(out,panel,single,main,*folders):
    cfg=read(use(panel,'checks.json'))
    assert cfg['mode']=='replacement' and cfg['plan']==sha(ROOT/PLAN)
    main0=read(use(main,'checks.json'));assert main0['panel']==cfg['public']
    models,stats=read_models(panel,folders)
    assert set(models)==set(main0['stats']) and len(models)==40
    base=rows(use(main,'samples.jsonl'))
    assign={v['i']:v for v in rows(use(panel,'assignments.jsonl'))}
    variants=rows(use(panel,'cases.jsonl'))
    mapping=read(use(single,'mapping.json'))
    merged,debug=assemble(base,variants,assign,models,mapping)
    assert len(merged)==208 and len(variants)==109
    for name in models:
        assert debug['recalculated'][name]==cfg['affected']
    lines(out/'samples.jsonl',merged)
    clusters={e['q']:e['cluster'] for e in rows(use(cfg['source'],'math.jsonl'))}
    for name in ('all','stage','dev'):
        data=[e for e in merged if name=='all' or e['part']==name]
        report=overall(data)
        contrast=comparisons(report['groups'])
        report['paired']={metric:paired(data,contrast,clusters,metric) for metric in MEASURES}
        old=read(use(cfg['retrieval'],name+'.json'))['counts']
        for k,v in ARMS.items():
            real=report['counts'][k+'.rule']
            assert all(real[l]==old[v][r] for l,r in [('both','right'),('used','used'),('available','both'),('mislink','wrong')])
        write(out/(name+'.json'),report)
        print(name,{k:round(e['used']*len(data),2) for k,e in report['means'].items() if k.startswith('dual.') and '/' not in k})
    write(out/'checks.json',dict(main=main,runs=folders,verified=stats,repeat=debug,seed=SEED,permutations=5000,api=0))
