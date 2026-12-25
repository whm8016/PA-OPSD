"""Freeze materials, comparisons, stop rules and evaluation before seeing new outputs."""
from . import *
import datetime,json

DATA=R/'data02'
AUD=R/'audit02'
BUNDLE="96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e"
SMOKE=[72,38,77,79] if R.name=='core26_20261221_r2' else [124,11,31,0]
SPECS={'raw':['none',False,False], 'b0':['parent',False,False],
       'b1':['full',False,False], 'b2':['full',True,False],
       'b3':['first',False,False], 'b4':['first',True,False],
       'b5':['full',True,True], 'b6':['first',True,True]}

def definition():
    a=read(AUD/'verified.json');d=read(DATA/'verified.json')
    revised=R.name=='core26_20261221_r2'
    assert sha(AUD/'verified.json')==d['audit'] and d['script']==sha(S/('repair.py' if revised else 'build.py')) and a['source_code']==sha(S/'audit.py')
    if revised:
        assert d['review']==a['review'] and a['review']==sha(R.parent/'core26_20261221_r1/referents01/verified.json')
        assert d['revision_description']==sha(R/'复测约定.md')
        assert d['first_changed']==[39,78,80] and d['full_changed']==[3,9,14,20,22,24,34,46,48,73,89,100]
    for root,m in [(AUD,a),(DATA,d)]:
        assert all(sha(root/f)==v for f,v in m['files'].items())
    assert sha(PRE/'code.zip')==BUNDLE and len(set(a['fit']))==128 and len(set(a['dev']))==140
    assert set(a['fit']).isdisjoint(a['dev']) and d['counts']==dict(X=99,H=22,M=6,E=1)
    frozen=dict(panel=a['panel'],parents=dict(teacher=BASE,student=BASE),proposal=a['proposal'],
        archive=BUNDLE,device=GPU,port=PORT,audit=sha(AUD/'verified.json'),data=sha(DATA/'verified.json'),
        fit=a['fit'],dev=a['dev'],sealed=False,smoke=SMOKE,
        probe=dict(primary=['E-A','E-B'],secondary=['C-A','D-A','F-A'],
            order='AB C D E F = prep, reminder, reason, checked fact, reason + fact, revised text'.replace('AB ','A B '),
            endpoint='mean log p(checked) minus mean log p(replaced) from the original cached student prefix, no EOS',
            diagnostic='same first divergent token pair, student-logit negative gradient of KL(P_teacher || Q_student), temp=1, single distribution',
            population='29 audited + 99 unchanged. Measure one actual reference for each unchanged. Only primary effects impute zero difference for identical inputs.',
            gate='if both active E-A and E-B <=0 pause B5/6 for review. Intervals crossing zero are inconclusive. No substitution of best branch.'),
        arms=SPECS,loss='equal example weights, CE means on kept tokens, online forward KL means on all generated tokens including sampled stop. 50:50 when jointly trained, CE=1 otherwise.',
        correction='29 cached prefix+first only, prefix and EOS excluded. 99 revert to reviewed full including EOS.',
        feedback='only 29 verified, teacher only. Label as old identical learner & item evidence. Never presume present error. Report exposure and relevance separately.',
        optimizer=dict(name='AdamW',lr=5e-5,weight_decay=0,batch=4,clip=1.,steps=32,dropout=0,seed=42),
        rollout=dict(limit=192,temperature=.8,top_p=.95),dev_budget=dict(limit=320,greedy=True,batch=12),
        paired=['b6-b2','b6-b3','b6-b4','b5-b2','b4-b2','b3-b1','b2-b1','b6-b0','b0-raw'],
        estimation='20,000 paired bootstrap resamples by question ID seed 42 (also paired sign counts). Report exploratory estimates, not confirmatory selection.',
        readout='public first response only. Fixed classifier offline on 140. Preserve all failures. Official DK Content separate gated. Report independent supplemental math coverage/error/usable guidance, images unsupported unless evidenced. No claims of human validation.',
        api=0,stage='128 exploration; no 420 expansion, no inheritance without validation')
    if revised:
        frozen.update(revision=d['review'],description=d['revision_description'],prior=sha(R.parent/'core26_20261221_r1/plan.json'),
             correction='29 reviewed prefix+first only (3 clarified), prefix and EOS excluded. 99 revert to reviewed full including EOS.',
             linked_baselines=['raw','b0'])
    return frozen
def verify():
    plan=read(R/'plan.json')
    assert plan['definition']==definition()
    return plan['definition']
if __name__=='__main__':
    value=dict(frozen=datetime.datetime.now().astimezone().isoformat(),definition=definition())
    with (R/'plan.json').open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    print(sha(R/'plan.json'))
