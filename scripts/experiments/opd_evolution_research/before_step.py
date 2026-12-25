"""Fixed teacher just before the contested mathematical step. No scoring of real students."""
from .common import *
from .score import category,paired
from .focus import readbank
from collections import Counter,defaultdict
import csv,math
from statistics import mean

PLAN='动笔处约定.md'

def split_tokens(draft,anchor):
    text=decode(draft)
    assert text.count(anchor)==1
    before=text.split(anchor)[0]
    n=max(i for i in range(len(draft)+1) if before.startswith(decode(draft[:i])))
    rem=before[len(decode(draft[:n])):]
    assert decode(draft[:n])+rem==before and '\ufffd' not in decode(draft[:n])
    return draft[:n],rem

def build(source,bank):
    m=read(use(source,'info.json'))
    assert m['teacher_mode']=='joint' and m['n']==28
    refs=readbank(use(source,'statements.psv'))
    assert 7!=8 and (4+3==7) and (2+2)==4 and 4%5!=0 and 4%10==4
    inp={v['idx']:v for v in rows(use(source,'tasks.jsonl'))}
    tags={v['q']:v for v in rows(use(source,'samples.jsonl')) if v['kind']==0}
    labels=list(csv.DictReader(bank.read_text('utf8').splitlines(),delimiter='|'))
    assert len(labels)==28 and {t['q'] for t in labels}==set(tags)==set(refs)
    cases=[];meta=[]
    for z in labels:
        q=z['q'];b=tags[q];v=inp[b['idx']];i=b['real'];k=b['k'];seq=v['cuts'][k]
        assert decode(seq)==b['draft_text'] and v['q']==q and b['statement']==refs[q]
        prompts=v['prompts'];assert all(u['ids']==prompt(u['messages']) for u in prompts.values())
        assert len({len(prompts[a]['ids']) for a in 'NMS'})==1 and len({str(v['ids']) for v in prompts.values()})==4
        p,rem=split_tokens(seq,z['anchor']);j=len(p)
        forms=[rem+z['yes'],rem+z['no']]
        ans=list(map(encode,forms));n=len(ans[0])
        assert list(map(decode,ans))==forms and n==len(ans[1]) and ans[0]!=ans[1]
        assert all(decode(p+y)==decode(p)+t and t not in str(prompts) for y,t in zip(ans,forms,strict=True))
        width=len(prompts['M']['ids'])+j+n
        assert width<4096 and not set(ans[0]+ans[1])&{151643,151645}
        bit=int(hashstr('step1218/'+q)[:7],16)%2
        cases.append(dict(idx=i,q=q,u=v['u'],prompts=prompts,cuts=dict(at=p,empty=[]),answers=ans[::-1] if bit else ans,positive=bit))
        meta.append(dict(idx=i,q=q,layer=k,cluster=b['cluster'],before=decode(p),back=rem,yes=forms[0],no=forms[1],
             original=decode(seq),offset=j,anchor=z['anchor'],source=b['idx'],length=n,width=width,
             prefix_agrees=[seq[j:j+n]==y for y in ans],positive=bit))
    assert Counter(x['layer'] for x in meta)==dict(e=8,p=20)
    lead=[max((v for v in meta if v['layer']==k),key=lambda z:z['width'])['idx'] for k in 'ep']
    cases.sort(key=lambda v:lead.index(v['idx']) if v['idx'] in lead else v['idx']+500)
    return cases,meta,lead

def prepare(out,source):
    bank=DATA/'before_step.psv'
    cases,meta,lead=build(source,bank)
    (out/'pairs.psv').write_bytes(bank.read_bytes())
    lines(out/'tasks.jsonl',cases);lines(out/'samples.jsonl',meta)
    stats=dict(pilot=lead,n=len(cases),runs=list('PNMS'),teacher_mode='joint',origin=source,
       plan=sha(ROOT/PLAN),pairs=sha(bank),api=0,updates=0,skipped=sha(use(source,'uncertain.jsonl')),
       zero=[z['q'] for z in meta if not z['offset']],literal=sum(any(z['prefix_agrees']) for z in meta),
       tokens=16*sum(z['length'] for z in meta))
    write(out/'info.json',stats);print(stats)

def verify(out,stage):
    spec,r,cfg,end=audit_gpu(stage)
    assert spec['scope']=='teacher_replay' and end['unchanged'] and end['teacher']==spec['snapshot']==parent_check()
    assert cfg['trainable']==0 and not cfg['training'] and end['updates']==spec['planned_updates']==0
    assert spec['teacher_mode']==end['teacher_mode']=='joint' and end['disabled']==0
    src=spec['origin'];f=use(src,'tasks.jsonl');h=read(use(src,'info.json'))
    assert spec['panel']==sha(f) and h['plan']==sha(ROOT/PLAN) and h['runs']==spec['conditions']==list('PNMS')
    full,meta,lead=build(h['origin'],use(src,'pairs.psv'))
    assert rows(f)==full and rows(use(src,'samples.jsonl'))==meta and h['pilot']==lead
    rs=rows(ROOT/stage/'payload/tasks.jsonl')
    assert rs==full[:len(rs)] and len(rs)==(2 if spec['mode']=='pilot' else 28)
    by={x['idx']:x for x in meta}
    shift=read(r/'shift.json');assert len(shift)==2
    for t in shift:
        pos=len(rs[0]['prompts'][t['arm']]['ids'])+len(rs[0]['cuts']['at'])-1
        assert t['shift_error']==0 and t['wrong_by_one']>1 and t['offset']==pos and t['k']=='at'
    left={(x['idx'],k,a):x for x in rs for k in x['cuts'] for a in spec['conditions']}
    sums=defaultdict(dict);values=[];records=rows(r/'scores.jsonl');count=0
    for rec in records:
        i,k,a=rec['idx'],rec['k'],rec['arm'];x=left.pop((i,k,a));z=by[i];v=rec['obs'];p=x['positive'];split=rec['split']
        y,t=v[p],v[1-p];assert rec['q']==x['q']==z['q']
        assert rec['offset']==len(x['prompts'][a]['ids'])+len(x['cuts'][k])-1
        assert split==next(j for j,pair in enumerate(zip(*x['answers'])) if pair[0]!=pair[1])
        assert rec['common']==0 and y['lp'][:split]==t['lp'][:split]
        for g in v:
            assert len(g['lp'])==z['length'] and all(math.isfinite(val) and val<=0 for val in g['lp'])
            assert math.isclose(math.fsum(g['lp']),g['total'],abs_tol=1e-8);count+=len(g['lp'])
        margin=y['total']-t['total']
        b=dict(q=z['q'],idx=i,k=k,arm=a,layer=z['layer'],cluster=z['cluster'],len=z['length'],offset=z['offset'],
             right=int(margin>0),tie=int(margin==0),margin=margin,prob=1/(1+math.exp(-margin)),valid=y['total'],
             invalid=t['total'],first=y['lp'][split]-t['lp'][split],split=split)
        sums[i,k][a]=b;values.append(b)
    assert not left and len(records)==end['n'] and count==end['terms']
    for x in rs:
        i=x['idx']
        if not x['cuts']['at']:
            for a in 'PNMS':assert dict(sums[i,'at'][a],k='empty')==sums[i,'empty'][a]
    if spec['mode']=='full':
        assert count==h['tokens']
        c=read(use(spec['pilot'],'verified.json'))
        assert c['ok'] and c['mode']=='pilot' and c['worker']==spec['files']['probe_gpu.py'] and c['panel']==sha(f)
        _,d,_,_=audit_gpu(c['source'])
        assert rows(d/'scores.jsonl')==records[:16]
    lines(out/'samples.jsonl',values)
    write(out/'verified.json',dict(ok=True,source=stage,origin=src,mode=spec['mode'],api=0,updates=0,teacher_mode='joint',
          plan=h['plan'],worker=spec['files']['probe_gpu.py'],panel=sha(f),tokens=count,rows=len(values)))
    print(len(values),count)

def report(out,source):
    c=read(use(source,'verified.json'));assert c['ok'] and c['mode']=='full' and c['plan']==sha(ROOT/PLAN)
    sums=defaultdict(dict);scores=rows(use(source,'samples.jsonl'))
    for z in scores:sums[z['idx']][z['arm']+'_'+z['k']]=z
    assert len(sums)==28 and all(len(v)==8 for v in sums.values())
    fields=['right','margin','prob','valid','invalid','first']
    report={}
    for layer in ('p','e','all'):
        group=[v for v in sums.values() if layer=='all' or v['M_at']['layer']==layer]
        result={}
        for arm in 'PNMS':
            for k in ('at','empty'):
                w=[v[arm+'_'+k] for v in group]
                result[arm+'_'+k]=dict(n=len(w),right=sum(v['right'] for v in w),tie=sum(v['tie'] for v in w),
                   prob=mean(v['prob'] for v in w),margin=mean(v['margin'] for v in w))
        keys=[(a+'_'+k,b+'_'+k) for a,b in ('MN','MP','SM','SP','NP','SN') for k in ('at','empty')]+[(a+'_at',a+'_empty') for a in 'PNMS']
        for a,b in keys:
            data=[]
            for v in group:
                x,y=v[a],v[b]
                data.append(dict(idx=x['idx'],q=x['q'],cluster=x['cluster'],flip=category(y['margin'],x['margin']),
                            **{m:x[m]-y[m] for m in fields}))
            result[a+'-'+b]=paired(data,fields)|dict(flip=Counter(x['flip'] for x in data))
        report[layer]=result
    criterion=all(report['e']['M_at']['right']>=report['e'][b]['right']+2 and
                  report['p']['M_at']['right']>=report['p'][b]['right'] and
                  report['all']['M_at-'+b]['ci95']['prob'][0]>0 for b in ('P_at','N_at'))
    lines(out/'samples.jsonl',scores);write(out/'report.json',report)
    write(out/'info.json',dict(meets_condition=criterion,api=0,updates=0,source=source,plan=c['plan']))
    for k,r in report.items():print(k,[r[a+'_at']['right'] for a in 'PNMS'],r['M_at-N_at']['flip'],r['M_at-P_at']['flip'])
    print(criterion)
def run(out,mode,source):{'prepare':prepare,'verify':verify,'report':report}[mode](out,source)
