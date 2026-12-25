"""Binary membership on public history, without candidate padding. No per-student state."""
import json, argparse, sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from .aligned_live import validate, Harness as Base
from .official_pool import prepare
from .aligned_rank import subset
from .live import cc, messages, fields, SLOT, diagnose
from .live_gpu import sha, read

PROFILES=('original','revised')
INSTRUCTION=('历史为空就不提过去的具体题。仅用记录中确有的事实，正误不代表用过某个解法，'
             '不推断具体错因、用时或熟练度。同刻只表示先后顺序。题号和记录位置不向学生展示。')

def candidates(r,profile):
    if profile not in PROFILES: raise ValueError(profile)
    h=r['h']
    anchors=cc.make_card(r['now'],h)['evidence']
    roles=[anchors.get(k,{}).get('pos') for k in ('最近正确','最相似正确','最近错误','最相似错误')]
    s=subset(r,True)
    x=s['x']
    # Original supervision specifies IDs. Revised supervision specifies full event text.
    # Collapse duplicates before predicting membership. Never expose row IDs as features.
    representatives={}
    for j,t in enumerate(s['pool']):
        if profile=='revised' and t['pos'] not in roles: continue
        key=t['q'] if profile=='original' else h[t['pos']-1]
        representatives[key]=j
    if not representatives: return [],None
    js=list(representatives.values())
    positions=[s['pool'][j]['pos'] for j in js]
    extra=np.array([[p==a for a in roles]+['-image_' in h[p-1]] for p in positions],dtype=float)
    ctx=np.array([len(js),len(x),x[:,4].mean(),x[:,5].min(),(x[:,5]==0).sum(),
                  '-image_' in r['now'],len(fields(r['now'])['concepts']),len(set(roles)-{None})])
    x=x[js]
    feats=[x,extra,np.tile(ctx,(len(js),1))]
    for col in (0,1,5,9,26,27,29,32,33):
        vals=(-1 if col==5 else 1)*x[:,col]
        feats.extend([(vals-vals.max())[:,None],(vals==vals.max())[:,None]])
    return positions,np.hstack(feats)

def classifier(seed=42):
    return ExtraTreesClassifier(n_estimators=192,random_state=seed,n_jobs=1,max_features='sqrt',
                                bootstrap=False,min_samples_leaf=1)

def pick(scores,minimum=.5,first=.5):
    idx=np.argsort(-np.array(scores),kind='stable')
    return [int(i) for j,i in enumerate(idx) if scores[i]>= (first if j==0 else minimum)]

def display(r,positions,pred,profile):
    hist=[r['h'][p-1] for p in positions]
    card={k:v for k,v in r['card'].items() if k!='同题型相关历史'}
    card.update({SLOT:hist,'原始历史位置':positions,'与当前题同刻的历史位置':[p for p in positions if p in r['tied']]})
    public=messages(r['now'],dict(prediction=pred,card=card))
    public[0]['content']+=INSTRUCTION
    return dict(id=r['id'],prediction=pred,public=public,positions=positions,
                chosen=[fields(t)['qid'] for t in hist],profile=profile)

class Harness:
    def __init__(self,folder,profile):
        if profile not in PROFILES: raise ValueError(profile)
        folder=Path(folder)
        pins=read(folder/'manifest.json')
        if pins['code']!=sha(Path(__file__)) or any(sha(folder/k)!=v for k,v in pins['files'].items()):
            raise ValueError('Changed trained assets')
        self.base=Base(folder/'public').base
        self.model=joblib.load(folder/(profile+'.joblib'))
        self.profile=profile
        self.cut=pins['cuts'][profile]
    def predict(self,row):
        r=prepare(validate(row),self.base.paths)
        ps,x=candidates(r,self.profile)
        scores=[] if not ps else self.model.predict_proba(x)[:,1]
        return display(r,[ps[j] for j in pick(scores,**self.cut)],diagnose(r['v'],self.base.model),self.profile)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ['bundle','input','output']: ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--profile',required=True,choices=PROFILES)
    a=ap.parse_args()
    m=Harness(a.bundle,a.profile)
    with a.input.open(encoding='utf8') as f,a.output.open('x',encoding='utf8') as g:
        for line in f:
            print(json.dumps(m.predict(json.loads(line)),ensure_ascii=False),file=g)
