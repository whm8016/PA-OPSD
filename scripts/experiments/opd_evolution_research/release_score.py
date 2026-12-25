"""Paired route-effect ledger. Never change the underlying prompt or repair a reply."""
from .common import *
from .release_join import SEAL,PLAN
from .score import paired
from collections import defaultdict
def run(out,release,study):
    h=read(use(release,'info.json'))
    md=read(use(study,'info.json'));full=read(use(md['readout'],'info.json'))
    assert h['deploy']==full['deploy'] and h['tests']==list(range(5)) and h['failed_keys']==0
    assert h['seal']==SEAL and h['plan']==sha(ROOT/PLAN)
    states={r['idx']:r for r in rows(use(release,'samples.jsonl')) if r['role']=='dev'}
    prompts={r['idx']:r['prompts'] for r in rows(use(h['deploy'],'public.jsonl'))}
    data=defaultdict(dict)
    for x in rows(use(study,'samples.jsonl')):
        if x['field'] not in ('J','T','A','B','H'):continue
        i=x['idx'];r=states[i]
        assert (x['id'],x['q'],x['u'],x['image'])==(r['id'],r['q'],r['u'],r['image'])
        action=x['route']
        assert action==r['routes'].get(x['field'],x['field'])
        assert x['input_hash']==hashstr(json.dumps(prompts[i][action]['ids']))
        assert x['field']!='H' or x['input_hash']==r['input_sha']
        assert x['tag'] is None or not x['image']
        data[x['model']][i,x['field']]=x
    complete=[k for k,v in data.items() if len(v)==5*140]
    assert complete
    samples=[];stats={}
    for model in complete:
        m=data[model]
        for option in ('operation','same_condition_role'):
            seq=[]
            for i,v in states.items():
                c=v['channels'][option];local=c['bounded']
                assert set(local['events'])<=set(v['card_ids'])
                move=local['route']
                if move!=v['routes']['T']:assert local['n'] and local['events']
                x=m[i,move];y=m[i,'T'];j=m[i,'J']
                switched=x['input_hash']!=y['input_hash']
                assert (move!=v['routes']['T'])==switched
                assert x['prediction']==y['prediction']==j['prediction']
                if not switched:assert x['contents']==y['contents']
                if move==j['route']:assert x['contents']==j['contents']
                row=dict(model=model,key=option,idx=i,q=x['q'],cluster=x['cluster'],image=x['image'],n=local['n'],
                    route=move,T=y['route'],J=j['route'],prior=v['prior'],score=local['score'],visible=c['visible'],
                    changed_input=switched,changed_text=x['contents']!=y['contents'],
                    text=x['contents'],control=y['contents'],old=y['tag'],new=x['tag'],grade=None)
                if not x['image']:
                    assert x['tag'] and y['tag']
                    row['grade']={k:x[k]-y[k] for k in ('finished','error','answer','uncertain','empty','capped')}
                seq.append(row)
            samples+=seq
            text=[x for x in seq if x['grade']];t=[dict(q=x['q'],cluster=x['cluster'],**x['grade']) for x in text]
            assert len(seq)==140 and len(t)==86
            stats[model+'@'+option]=dict(n=140,tested=86,switch=sum(z['changed_input'] for z in seq),
              switch_text=sum(z['changed_input'] for z in text),different=sum(z['changed_text'] for z in seq),
              questions=[z['q'] for z in seq if z['changed_input']],
              gain=sum(z['finished']>0 for z in t),loss=sum(z['finished']<0 for z in t),paired=paired(t,tuple(text[0]['grade'])))
            print(model,option,[(z['q'],z['T'],z['route'],z['old'],z['new']) for z in seq if z['changed_input']])
    lines(out/'samples.jsonl',samples)
    write(out/'results.json',stats)
    write(out/'info.json',dict(release=release,study=study,models=complete,api=0,steps=0,plan=h['plan']))
