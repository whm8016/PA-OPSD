"""Natural support only. Do not treat differences in free replies as pedagogical quality."""
from collections import Counter,defaultdict
from itertools import combinations
from .common import *
from .matrix import views
def visible(x,mode):
    body=x['messages'][1]['content']
    d=json.loads(body.split('\n学情记录\n')[1].split('\n预测诊断：')[0])
    hs=d['可引用历史'];provided={}
    for card in hs:
        cid=card.splitlines()[0].strip('[]')
        timestamp=card.rsplit('时间: ',1)[-1].splitlines()[0]
        answer=card.rsplit('结果: ',1)[-1]
        assert answer in ('正确','错误')
        provided.setdefault(cid,set()).add((timestamp,int(answer=='正确')))
    assert len(hs)==len(mode['cards'][1])
    check={}
    for r in mode['cards'][1]:
        assert r['time']<mode['time']
        check.setdefault(r['q'],set()).add((r['time'],r['correct']))
    assert check==provided and prompt(x['messages'])==x['ids']
    ys={k:sorted({e for _,e in v}) for k,v in provided.items()}
    return dict(codes=ys,n=d['相关作答数'],hit=d['正确数'],last=d['距最近相关作答天数'])
def opposite(a,b):
    return sorted(k for k,v in a.items() if k in b and len(v)==len(b[k])==1 and v!=b[k])
def combine(a,b):
    assert a['idx']!=b['idx'] and a['q']==b['q'] and a['image']==b['image']
    both=sorted(set(a['codes'])&set(b['codes']))
    cross=opposite(a['codes'],b['codes'])
    same=a['diag']==b['diag'] and a['strategy']==b['strategy']
    move=a['action']!=b['action']
    return dict(i=a['idx'],j=b['idx'],q=a['q'],image=a['image'],shared=both,opposite=cross,
            same_front=same,move=move,equal_start=same and not move,comparable=bool(same and not move and cross),
            same_cards=set(a['codes'])==set(b['codes']),opposed_same_operation=sorted(set(cross)&set(a['op'])&set(b['op'])),
            same_count=a['n']==b['n'] and a['hit']==b['hit'],coded=a['coded'] and b['coded'],
            same_public=a['J_hash']==b['J_hash'],same_stem=a['stem']==b['stem'])
def describe(v):
    return dict(pairs=len(v),students=len({i for z in v for i in (z['i'],z['j'])}),
                q=len({z['q'] for z in v}),distribution=dict(Counter(z['q'] for z in v)))
def run(out,release,readout):
    cfg=read(use(release,'info.json'));h=read(use(readout,'info.json'))
    assert h['deploy']==cfg['deploy']
    dep=read(use(cfg['deploy'],'info.json'));source=dep['source']
    states={x['idx']:x for x in rows(use(release,'samples.jsonl')) if x['role']=='dev'}
    inputs=rows(use(source,'public.jsonl'));raw=rows(use(cfg['deploy'],'public.jsonl'))
    assert len(inputs)==len(raw)==len(states)==140
    seen={}
    for v in raw:
        i=v['idx'];item=inputs[i];s=states[i];c=views(v)
        assert (s['u'],s['q'],s['id'])==(item['u'],item['q'],item['id']) and s['id']==inputs[i]['id']
        a=visible(c['J'],item);b=visible(c['H'],item);assert a==b
        t=c['J']['messages'][1]['content'];body=t.split('\n学情记录\n')[0]
        # A visible operation has been independently checked against the original history, including time.
        # Map to card IDs only when all displayed records can be linked uniquely.
        ch=s['channels']['operation'];ids=s['card_ids'];op=set(ch['visible'])
        assert not op or op<=set(ids)
        # Do not guess the order of a sorted id set. Reconstruct from archived event IDs below.
        assert v['aliases']['J']==s['routes']['J']
        di=t.split('\n预测诊断：')[1].splitlines()[0];st=t.split('\n教学策略：')[1].splitlines()[0]
        assert di==item['prediction'] and t.startswith(body)
        seen[i]=dict(idx=i,q=s['q'],image=s['image'],diag=di,strategy=st,action=v['aliases']['J'],stem=body.split('\n时间: ')[0],
           coded=s['coded'],op_ids=sorted(op),op=[],**a,
           J_hash=hashstr(json.dumps(c['J']['ids'])),H_hash=hashstr(json.dumps(c['H']['ids'])))
    from .deploy import audited
    need={i for v in seen.values() for i in v['op_ids']}
    index={x['i']:x for x in rows(audited('events.jsonl')) if x['i'] in need}
    for y in rows(audited('outcomes_A.jsonl')):
        if y['i'] in need:
            x=index[y['i']];assert x['t']==y['reveal'] and 'correct' not in x
            x['correct']=1-y['miss']
    assert set(index)==need
    for i,u in seen.items():
        for e in u.pop('op_ids'):
            x=index[e];assert x['q'] in u['codes'] and x['u']==states[i]['u'] and x['t']<states[i]['cutoff']
            assert any((y['q'],y['correct'],y['time'])==(x['q'],x['correct'],x['t']) for y in inputs[i]['cards'][1])
            u['op'].append(x['q'])
    cases=[combine(a,b) for a,b in combinations(sorted(seen.values(),key=lambda v:v['idx']),2) if a['q']==b['q']]
    sub={'same_q':lambda z:True,'front':lambda z:z['same_front'],'same_start':lambda z:z['equal_start'],
        'common':lambda z:z['shared'],'opposite':lambda z:z['opposite'],'front_opposite':lambda z:z['opposite'] and z['same_front'],
        'comparable':lambda z:z['comparable'],'identical_cards':lambda z:z['comparable'] and z['same_cards'],
        'same_operation':lambda z:z['comparable'] and z['opposed_same_operation'],
        'coded':lambda z:z['comparable'] and z['coded'],'same_count':lambda z:z['comparable'] and z['same_count'],
        'matched_stem':lambda z:z['comparable'] and z['same_stem'],'same_public':lambda z:z['same_public']}
    summary={k:dict(all=describe([x for x in cases if cond(x)]),text=describe([x for x in cases if cond(x) and not x['image']])) for k,cond in sub.items()}
    groups=defaultdict(dict)
    for t in rows(use(readout,'samples.jsonl')):
        i=t['idx'];f=t['field'];n=t['model']
        if f not in ('J','H'):continue
        assert t['input_hash']==seen[i][f+'_hash']
        assert t['prediction']==seen[i]['diag'] and t['q']==seen[i]['q'] and i not in groups[n,f]
        groups[n,f][i]=t
    focus=[z for z in cases if z['comparable']]
    matched=[];counts={}
    for (n,f),vs in groups.items():
        assert len(vs)==140;label=n+'@'+f
        sc=[]
        for z in focus:
            a=vs[z['i']];b=vs[z['j']]
            assert a['input_hash']!=b['input_hash']
            common=set(a['ids'])&set(b['ids'])&set(z['opposite'])
            both=bool(common)
            sc.append(dict(variant=label,q=z['q'],i=z['i'],j=z['j'],same=a['contents']==b['contents'],
                  both=both,opposite=z['opposite'],cited=sorted(common),a=a['contents'],b=b['contents']))
        counts[label]=dict(n=len(sc),same=sum(v['same'] for v in sc),shared_opposite=sum(v['both'] for v in sc),
                          unchanged_on_shared=sum(v['same'] and v['both'] for v in sc))
        matched+=sc
    assert all((not z['opposite']) or (not z['same_public']) for z in cases)
    lines(out/'samples.jsonl',cases);lines(out/'exposure.jsonl',list(seen.values()));lines(out/'reply_pairs.jsonl',matched)
    write(out/'report.json',dict(exposure=summary,coincidence=counts))
    write(out/'info.json',dict(release=release,readout=readout,deploy=cfg['deploy'],api=0,steps=0,
        reason='Natural observational pairs. No invented learner profiles, no teaching score.'))
    print([(k,x['all']['pairs'],x['all']['students'],x['all']['q']) for k,x in summary.items()])
