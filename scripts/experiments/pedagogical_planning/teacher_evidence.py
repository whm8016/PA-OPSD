"""Probabilities of two checked full equations on the identical observed plan prefix. No training."""
from .common import *
from .panels import sample,read_plans,panel_arm,encode,encoder
from .math_cards import CASES,tail,neutral,check
from .paired import boot_rows
import numpy as np
CONDITIONS=['plain','neutral','privileged']
def sign(t):return 'right' if t['margin']>0 else 'wrong' if t['margin']<0 else 'tie'
def stats(v,w):
    v=np.array(v,dtype=float)
    return dict(average=float(v.mean()),median=float(np.median(v)),ci95=np.quantile(w@v,[.025,.975]).tolist(),
           improved=int((v>1e-8).sum()),worse=int((v< -1e-8).sum()),unchanged=int((abs(v)<=1e-8).sum()))
def pair(g,a,b,w):
    p=[(t[a],t[b]) for t in g]
    z=Counter((sign(x),sign(y)) for x,y in p)
    fields=['margin','immediate','correct_prob','correct']
    return dict(n=len(p),transition={s+'_to_'+d:y for (s,d),y in z.items()},repair=z['wrong','right'],harm=z['right','wrong'],
        **{key:stats([float(y[key])-float(x[key]) for x,y in p],w) for key in fields})
def run(out,phase):
    meta=load(pin(phase,root=NEW));assert meta['mode']=='math' and meta['checked']
    group=sample(meta['split'],meta['gate'])
    plan_stage,card_stage=meta['params'];plans=read_plans(group,plan_stage)
    cards={x['q']:x for x in rows(pin(card_stage,'samples.jsonl',NEW))}
    gpu=NEW/meta['gpu']
    jobs={x['key']:x for x in rows(gpu/'payload/tasks.jsonl')}
    assert sha(gpu/'payload/tasks.jsonl')==meta['tasks']
    z={(m['u'],m['condition']):m for m in rows(pin(phase,'samples.jsonl',NEW))}
    assert len(z)==len(group)*3
    checks=[];public=[];private=[]
    for t in group:
        u=t['u'];q=t['q'];card=cards[q];p=plans[u,'own']
        role,good,foil,x,y,tip=CASES[q]
        assert check(q)=={k:v for k,v in card.items() if k not in ('neutral','count')}
        stem=panel_arm(t,'own')
        assert encoder().decode(p['tokens'])==p['choice']
        prefix=stem['ids']+p['tokens']
        d=dict(u=u,q=q,cluster=t['cluster'],split=t['split'],choice=p['choice'],status=p['link']['status'])
        tests={};expected=None
        for c,n in [('plain',tail(role,None)),('neutral',neutral(role,tip)),('privileged',tail(role,tip))]:
            y0=z[u,c];job=jobs[y0['key']];alts=job['alternatives']
            assert y0['q']==q and y0['student_plan']==p['choice'] and y0['student_job']==p['key']
            assert job['messages']==stem['messages'] and job['ids']==prefix+encode(n) and job['plan_tokens']==p['tokens']
            assert job['tail']==n and len(job['ids'])==y0['turn_length']
            j=y0['answer_index']
            assert job['texts'][j]==good and job['texts'][1-j]==foil
            if expected is None:expected=alts
            assert alts==expected and len(alts[0])==len(alts[1]) and all(a[-1]==151645 for a in alts)
            assert abs(y0['lp'][j]-y0['lp'][1-j]-y0['margin'])<1.e-6
            d[c]={k:y0[k] for k in ['margin','immediate','correct_prob','correct','tied','n','pivot','turn_length']}
            tests[c]=dict(suffix=encode(n),logp_right=y0['lp'][j],logp_wrong=y0['lp'][1-j],**d[c])
        assert d['privileged']['turn_length']==d['neutral']['turn_length']
        d['key']=hashlib.sha256((t['sample_id']+'|'+str(prefix)).encode()).hexdigest()
        d['note']=sign(d['neutral'])+'_to_'+sign(d['privileged'])
        checks.append(d)
        if meta['split']=='train':
            public.append(dict(key=d['key'],split='train',u=u,q=q,cutoff=t['t'],cluster=t['cluster'],messages=stem['messages'],
              prompt_ids=stem['ids'],trajectory=p['tokens'],choice=p['choice'],history=p['link'],
              legal=p['legal_top'],mass=p['legal_mass'],receipt=p['receipt'],plain_tail=tests['plain']['suffix']))
            private.append(dict(key=d['key'],split='train',role=role,correct=good,incorrect=foil,clue=tip,
                correct_ids=encode(good)+[151645],wrong_ids=encode(foil)+[151645],summaries=tests))
    dump(out/'samples.jsonl',checks)
    if public:
        assert len(public)==len(private)==6 and all(x['u']<=420 for x in public)
        dump(out/'train_public.jsonl',public);dump(out/'train_privileged.jsonl',private)
    w=boot_rows(checks);assert np.allclose(w.sum(1),1)
    dist={c:dict(rank=Counter(sign(t[c]) for t in checks),prob=float(np.mean([t[c]['correct_prob'] for t in checks])),
        mean_margin=float(np.mean([t[c]['margin'] for t in checks])),immediate=sum(t[c]['immediate']>0 for t in checks),
        near=sum(abs(t[c]['margin'])<1. for t in checks)) for c in CONDITIONS}
    contrasts={a+'_to_'+b:pair(checks,a,b,w) for a,b in [('neutral','privileged'),('plain','privileged'),('plain','neutral')]}
    write(out/'groups.json',dict(arms=dist,contrasts=contrasts))
    write(out/'verified.json',dict(phase=phase,split=meta['split'],items=len({x['q'] for x in checks}),n=len(checks),clusters=len(set(t['cluster'] for t in checks)),
       complete_same_prefix=True,equal_length=True,training_samples=len(public),api=0,updates=0,seed=1218,boot=50000))
    for c,v in dist.items():print(c,v)
    print('privileged vs equal neutral',contrasts['neutral_to_privileged']['transition'])
