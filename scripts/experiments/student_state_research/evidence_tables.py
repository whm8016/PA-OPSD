"""Export cross-checked aggregate tables with explicit denominators and source pointers."""
from common import *
import csv
from collections import defaultdict
from math import isclose
NAMES=['ms_score01','structure_score02','repeat_score01','relfit01','seqscore01','next_fit01',
       'contrast_score01','rank_score02','part_final02','novel_score01','relink01','math_links01','novelty01',
       'handoff03','struct_edges01','catalogue02','scope02','structure_parity01']
SPL=('train','stage','dev')
def save_table(out,file,data):
    path=out/(file+'.csv')
    fields=list(dict.fromkeys(k for a in data for k in a))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(data)
    with path.open(encoding='utf-8-sig',newline='') as f:
        assert sum(1 for _ in csv.DictReader(f))==len(data)
def ci_detail(d):
    flags={k:d.get(k) for k in ['point','win','lose','changed','p_boot','holm']}
    for key in ('person','cluster','both'):
        limits=d.get(key) or (None,None)
        flags.update({key+'_low':limits[0],key+'_high':limits[1],key+'_valid':d[key+'_valid']})
    return flags
def run(out):
    files=[];tables=defaultdict(list);matches=[]
    for k in NAMES:source(k)
    def get(name,key):
        path=source(name)/(key+'.json')
        info=read(path.parent/'status.json')['files'][path.name]
        checkfile(path,info['sha256'])
        files.append(path);return read(path)
    def insert(task,sp,cohort,root,key,v=None,pc=None,ci_file=None):
        if v is None:v=get(root,key)
        if pc is None:pc=v.get('ci',v.get('paired'))
        if ci_file:pc=get(root,ci_file)
        head=dict(task=task,split=sp,cohort=cohort,source=root+'/'+key+'.json',n=v['n'],people=v['people'],errors=v['errors'],clusters=v['clusters'])
        for k,x in v['loss'].items():
            rec=dict(**head,model=k,loss=x,brier=v['brier'][k])
            for g in ['within','same_time','close','tied_close']:
                q=v[g]
                rec[g+'_auc']=q['auc'][k] if q['auc'] else None
                rec[g+'_people']=q['people'];rec[g+'_pairs']=q['pairs']
            if v.get('calibration',{}).get(k):
                z=v['calibration'][k]
                rec.update(ece10=z['ece'],calibration_intercept=z['intercept'],calibration_slope=z['slope'])
                for val in z['bins']:
                    a=val.copy();a['bin_events']=a.pop('n')
                    tables['calibration'].append(dict(**head,model=k,**a))
                assert sum(g['n'] for g in z['bins'])==v['n']
                assert abs(sum(abs(g['predicted']-g['observed'])*g['mass'] for g in z['bins'])-z['ece'])<1e-10
            tables['metrics'].append(rec)
        for label,prot in v.get('rates',{}).items():
            a=dict(**head,intervention=label)
            for step,val in prot.items():
                a[step]=val['n'];a[step+'_people']=val['people'];a[step+'_pct']=val['share_all']*100.
            a.update(changed_when_eligible=prot['probability']['share_eligible'],eligible_among_supported=prot['eligible']['share_supported'])
            assert a['probability']<=a['eligible']<=a['supported']<=v['n']
            tables['replacements'].append(a)
        if pc:
            assert pc['n']==v['n'] and pc['nusers']==v['people']
            for kind in ('loss','auc'):
                z=pc[kind]
                if not z:continue
                levels=v['loss'] if kind=='loss' else v['within']['auc']
                for lab,s in z.items():
                    add,ref=lab.split('-')
                    assert abs(levels[add]-levels[ref]-s['point'])<1e-10
                    tables['comparisons'].append(dict(**head,stat=kind,candidate=add,control=ref,
                           metric_users=v['people'] if kind=='loss' else v['within']['people'],
                           candidate_value=levels[add],control_value=levels[ref],draws=pc['draws'],**ci_detail(s)))
        matches.append(dict(**head,models=len(v['loss']),intervals=len(pc['loss']) if pc else 0))
    for sp in SPL:
        for task in ['A','B']:
            n=task+'_'+sp
            insert(task,sp,'fixed','ms_score01',n,ci_file=n+'_ci')
        for group in ('all','initial','repeated'):
            root='next_fit01'
            insert('next',sp,group,root,'summary',get(root,'summary')[sp+'_'+group])
        for name in ['full','subject']:
            for sub in ['all','intact','different']:
                insert('B_paths',sp,name+'_'+sub,'relfit01',f'{name}_{sp}_{sub}')
        for root,task,groups in [
             ('structure_score02','A_math',['all','coded','new_coded','operation','same_condition','same_role','same_condition_role','transfer','strict_transfer','different_condition','different_role']),
             ('contrast_score01','A_within_prior_batch',['all','semantic','path','operation','direction','no_peer','peer1_9','peer10'])]:
            for label in groups:
                key=sp+'_'+label
                if (source(root)/(key+'.json')).exists():insert(task,sp,label,root,key)
        for k in ('fixed','operation','same_role','same_condition_role','transfer','strict_transfer'):
            for sub in ('all','untied','tied','intact','changed'):
                key=f'{k}_{sp}_{sub}'
                if (source('repeat_score01')/(key+'.json')).exists():
                    insert('B_math',sp,k+'_'+sub,'repeat_score01',key)
        for k in ('operation','same_role','same_condition_role','transfer','strict_transfer'):
            for sub in ('new_evidence','only_new','covered'):
                key=f'{sp}_{k}_{sub}'
                if (source('novel_score01')/(key+'.json')).exists():insert('A_additional',sp,k+'_'+sub,'novel_score01',key)
        seq=get('seqscore01',sp)
        insert('A_neural',sp,'mean_probability','seqscore01',sp,seq['ensemble'],ci_file=sp+'_ci')
        for seed,obs in seq['seeds'].items():insert('A_neural',sp,seed,'seqscore01',sp,obs)
        for mode,x in seq['changes'].items():
            tables['sequence_replacement'].append(dict(split=sp,method=mode,n=seq['ensemble']['n'],**x))

        for root,cohorts in [('part_final02',['all','mixed']),('contrast_score01',['parts'])]:
            for cohort in cohorts:
                z=get(root,sp+'_'+cohort)
                for k,v in z['contrasts'].items():
                    assert abs(v['total']['estimate']-v['count']['estimate']-v['location']['estimate'])<1e-10
                    for field,item in v.items():
                        a,b=k.split('-')
                        tables['decomposition'].append(dict(source=root,split=sp,cohort=cohort,n=z['n'],people=z['people'],
                            mixed_batches=z['mixed'],batches=z['batches'],part=field,candidate=a,control=b,
                            candidate_value=z['levels'][a][field],control_value=z['levels'][b][field],
                            estimate=item['estimate'],person_low=item['student_interval'][0],person_high=item['student_interval'][1],
                            drop_one_min=item['leave_cluster_min'],drop_one_max=item['leave_cluster_max']))
        for label in ('all','close'):
            z=get('rank_score02',sp+'_'+label)
            for metric in ('auc','pairloss'):
                for nm,v in z[metric]['ci'].items():
                    a,b=nm.split('-')
                    tables['ranking'].append(dict(split=sp,cohort=label,stat=metric,pairs=z['pairs'],users=z['people'],
                        candidate=a,control=b,candidate_value=z[metric]['levels'][a],control_value=z[metric]['levels'][b],**ci_detail(v)))
        rate=get('rank_score02',sp+'_location')
        for nm,v in rate['ci'].items():
            a,b=nm.split('-')
            tables['ranking_location'].append(dict(split=sp,mixed=rate['mixed'],n=rate['n'],people=rate['people'],
                        candidate=a,control=b,candidate_value=rate['location'][a],control_value=rate['location'][b],
                        estimate=v['estimate'],person_low=v['student_interval'][0],person_high=v['student_interval'][1],
                        drop_one_min=v['leave_cluster_min'],drop_one_max=v['leave_cluster_max']))
        for name in ('relink01','math_links01'):
            for k,val in get(name,'summary').items():
                m=val[sp]
                assert sum(m.get(s,0) for s in ('same','gained','lost','switch','both_absent'))==m['anchors']
                assert m['counted']+m['collision_removed']==m['linked']
                tables['pairing'].append(dict(source=name,split=sp,rule=k,**m))
        for k,v in get('contrast_score01',sp+'_all')['coverage'].items():
            tables['historical_contrast'].append(dict(split=sp,attribute=k,**v))
    for k,rows0 in get('novelty01','summary').items():
        for domain,v in rows0.items():
            for key,scope in v.items():tables['coverage'].append(dict(domain=domain,criterion=k,reference=key,**scope))
    for name,tb in tables.items():save_table(out,name,tb)
    lines(out/'samples.jsonl',matches);sign(out,sorted(set(files)))
    spec=dict(rows={k:len(v) for k,v in tables.items()},groups=len(matches),verified=True,files=len(set(files)))
    save(out/'verified.json',spec);print(spec)
