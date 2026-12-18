"""Audit actual generated strings, role allocations, optimizer continuity, and paired feedback."""
from .panel import *
from .objective import focus,plan
from ..tutor_repair.task import status
from ..tutor_admit.explicit import status as explicit
from ..tutor_admit.assess import p_exact
from collections import Counter
import math
keys=['common1','plain1','live2','fixed2','plain2','live','fixed','plain']
def confirm(o,train='train02',test='test01'):
    o.mkdir()
    b=o.parent;folder=b/train
    tok=Tokenizer.from_file(str(TOK))
    init=read(b/'binding.json')
    assert init['parent']==digest(START)==read(folder/'config.json')['parent']
    assert init['plan']==digest(b/'预注册.md')
    assert all(digest(b/'panel01'/k)==v for k,v in init['files'].items())
    assert read(folder/'bound.json')['schedule']==digest(b/'训练对照.md')
    done=read(folder/'done.json')
    assert done['reset'] and all(digest(folder/k)==v for k,v in done['sha'].items())
    assert rows(folder/'replay.jsonl')==[dict(same=True,loss_error=0.,norm_error=0.)]
    assert read(folder/'entry.json')['script']==digest(Path(__file__).with_name('cycles.py'))
    assert all(digest(Path(__file__).with_name(k))==v for k,v in read(folder/'bound.json')['files'].items())
    ts=rows(b/'build01/examples.jsonl');hold=rows(b/'panel01/reserve.jsonl')
    assert digest(b/'build01/examples.jsonl')==read(folder/'bound.json')['data']
    assert len(ts)==12 and len(hold)==10 and len({facts(t)[0] for t in hold})==10
    for t,y in zip(ts,rows(b/'start01/fit.jsonl'),strict=True):
        assert t['opening']==y['tokens'][:len(t['opening'])]
        assert tok.decode(t['target'],skip_special_tokens=True)==''.join(t['segments'][1:])
    data={}
    for k in keys+['parent_replay']:
        during=k in keys[:5]
        xs=rows(folder/(k+'.jsonl'))
        if k!='parent_replay':
            assert read(folder/(k+'_done.json'))['sha']==digest(folder/(k+'.jsonl'))
        for x,t in zip(xs,ts if during else hold,strict=True):
            assert all(x[a]==t[a] for a in ['id','i','prediction','prompt'])
            assert x['content']==tok.decode(x['tokens'],skip_special_tokens=True)
            assert all(x[a]==v for a,v in status(t,x['content']).items())
            assert 0<len(x['tokens'])<=192
        data[k]=xs
    data['parent']=rows(b/'start01/fit.jsonl')
    assert all(x['unchanged'] for x in rows(folder/'inference.jsonl'))
    labs={};conflicts=[]
    def marks(k,location,people):
        score=b/(location+'_score')
        assert digest(score/'audit.jsonl')==read(score/'summary.json')['sha']
        assert digest(b/location/'answers.jsonl')==read(b/location/'done.json')['sha']
        group=[x for x in rows(score/'audit.jsonl') if x['name']==k]
        for a,t,g in zip(group,people,data[k],strict=True):
            assert a['i']==t['i'] and g['content']==a['text']
            assert a['checked']==(a['ok'] and explicit(t,g['content']))
            assert a['linked']==(a['checked'] and a['use'])
            labs[k,a['i']]=a
    marks('parent','init01',ts)
    for k in keys[:5]:marks(k,train+'_grade_'+k,ts)
    for k in ['parent_replay','plain','fixed','live']:marks(k,test,hold)
    # Record recurrences rather than inferring change purely from scores.
    for t in ts:
        i=t['i']
        for a,c in [('parent','common1'),('common1','live2'),('live2','fixed2'),('parent','plain1'),('plain1','plain2')]:
            u,v=labs[a,i],labs[c,i]
            if u['text']==v['text'] and u['code']!=v['code']:conflicts.append([i,a,c,u['code'],v['code']])
    schedule=rows(folder/'schedule.jsonl')
    assert [x['key'] for x in schedule]==keys
    initial=read(folder/'bound.json')['parent']
    all_steps=rows(folder/'steps.jsonl')
    all_tokens=rows(folder/'tokens.jsonl')
    assert len(all_steps)==24 and len(all_tokens)==96
    by={};mass={};moves={}
    for phase in schedule:
        k=phase['key'];prev=phase['previous']
        rec=done['meta'][k];kstep=[s for s in all_steps if s['tag']==k]
        assert digest(folder/(k+'.pt'))==rec['file']
        assert digest(folder/(k+'_adapter/adapter_model.safetensors'))==rec['model']
        assert kstep[0]['pre']==phase['start']==(done['meta'][prev]['end'] if prev else initial)
        assert kstep[-1]['post']==rec['end']
        assert len(kstep)==3 and all(x['pre']==y['post'] for x,y in zip(kstep[1:],kstep[:-1]))
        assert [x['step'] for x in kstep]==[3*(phase['round']-1)+n for n in (1,2,3)]
        assert [i for x in kstep for i in x['ids']]==[t['i'] for t in ts]
        assert all(x['grad']>0 and x['nonzero']==392 and x['frozen'] and x['change']>0 and x['lr']==2e-5 for x in kstep)
        blocks=[x for x in all_tokens if x['tag']==k]
        for t,x in zip(ts,blocks,strict=True):
            i=t['i'];code=phase['codes'][str(i)]
            source=phase['role_source']
            if source=='uniform':assert k.startswith('plain') and code=='O+'
            else:
                assert source=={'live':'live2','live2':'common1'}.get(k,'parent')
                exp=labs[source,i]['code']
                if exp=='?':exp=by[prev,i]['code']
                assert code==exp
            ids,cut,labels,w=plan(t,code)
            assert x['i']==i and x['cut']==cut and x['labels']==labels and x['role']==t['role']
            assert x['w']==w and x['scale']==.25 and x['code']==code and math.isclose(sum(w),1)
            assert min(x['l1'])>0 and len(x['logit_grad'])==len(labels) and all(-.251<=v<=1e-7 for v in x['logit_grad'])
            assert all(math.isclose(v,sum(p for p,r in zip(w,t['role']) if r==role)) for role,v in enumerate(x['mass']))
            by[k,i]=x
        mass[k]=[sum(x['mass'][j] for x in blocks)/len(ts) for j in range(3)]
    summaries={}
    for k,steps in dict(plain=['plain1','plain2','plain'],fixed=['common1','fixed2','fixed'],live=['common1','live2','live']).items():
        a=[x for x in all_steps if x['tag'] in steps]
        assert len(a)==9
        summaries[k]=dict(n=len(a),ntoken=sum(x['tokens'] for x in a),grad_min=min(x['grad'] for x in a),
            grad_max=max(x['grad'] for x in a),delta=done['meta'][k]['from_parent'],peak=max(x['peak'] for x in a))
    for a,c in [('live2','fixed2'),('live','fixed')]:
        drift=0;diff=[]
        for t in ts:
            i=t['i'];x=by[a,i];y=by[c,i]
            assert x['labels']==y['labels'] and x['cut']==y['cut']
            distance=sum(abs(p-q) for p,q in zip(x['w'],y['w']))/2
            if distance>0:diff.append(i)
            drift+=distance/len(ts)
            add(o/'changes.jsonl',dict(i=i,arm=a,live=x['code'],frozen=y['code'],moved=distance,mass_live=x['mass'],mass_fixed=y['mass']))
        moves[a]=dict(changed=diff,avg_mass=drift)
    table=read(b/(test+'_score')/'summary.json')['counts']
    live=table['live']
    passed=all(live['linked']>table[k]['linked'] and all(live[c]<=table[k][c] for c in ['assume','math','direct']) for k in ['parent_replay','fixed','plain'])
    result=dict(summaries=summaries,mass=mass,moves=moves,identical_disputes=conflicts,metrics=table,passed=passed,
        replay=read(folder/'parent_compare.json'),source=digest(__file__),weights={k:done['meta'][k]['model'] for k in keys[-3:]})
    write(o/'verified.json',result)
    print(moves,table,passed)
if __name__=='__main__':confirm(Path(sys.argv[1]),*sys.argv[2:])
