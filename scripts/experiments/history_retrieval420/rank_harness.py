"""Single public entry for live inputs, teaching generation, and response-level auditing."""
import json,argparse,joblib
from pathlib import Path
from threadpoolctl import threadpool_limits
from .rank_v3 import features,choose
from .official_live import signature
from .official_pool import prepare
from .aligned_live import validate
from .evidence_card import levels,inspect,SYSTEM_TEXT
from .live import cc,fields,messages,diagnose,writer
from .live_gpu import read,sha
from ..study_cards.content_opsd import STRATEGIES

GUIDE=('先看主选题能否迁移一个具体步骤。只有宽泛标签相同、缺图导致条件不明或找不到共同步骤时，'
       '跳过该题。补充记录仅在更合适时选用。没有适合的例子就直接引导当前题。不要说“刚才”。')
def binding(b):
    return dict(version='content-rank-v3',base=signature(b),ranker=sha(b/'model.joblib'),
                code={k:sha(Path(__file__).with_name(k+'.py')) for k in
                ['rank_harness','rank_v3','aligned_rank','aligned_live','evidence_card','aligned_claims']},
                system=SYSTEM_TEXT+GUIDE)

def evidence(r):
    now=fields(r['now'])
    rows=cc.make_card(r['now'],r['h'])['evidence']
    return list(dict.fromkeys(v['pos'] for v in rows.values() if v['qid']!=now['qid']))

def build(r,rank,prediction,paths,protocol):
    h=r['h'];now=r['now']
    main=[a['pos'] for a in rank[:2]]
    support=[i for i in evidence(r) if i not in main]
    slots=main+support
    if any(j<1 or j>len(h) or fields(h[j-1])['qid']==fields(now)['qid'] for j in slots):
        raise ValueError('History identity mismatch')
    count,broad,tier=levels(now,h,paths)
    if broad!=[r['card']['正确数'],r['card']['相关作答数']]:raise ValueError('History statistics mismatch')
    records=[h[i-1] for i in slots]
    c={'分层统计（每条按最细关系计一次，依次为正确数和作答数）':count,
       '距最近共享标签作答天数':r['card']['距最近相关作答天数'],
       '主选题条数（按顺序在前，其余为补充记录）':len(main),
       '可引用历史':records,'原始历史位置':slots,'对应知识关系':[tier[j-1] for j in slots],
       '与当前题同刻的历史位置':[i for i in slots if i in r['tied']]}
    public=messages(now,dict(prediction=prediction,card=c))
    public[0]['content']=SYSTEM_TEXT+GUIDE
    return dict(id=r['id'],protocol=protocol,public=public,prediction=prediction,
                strategy=STRATEGIES[prediction],positions=slots,main=main,support=support,
                ranking=rank,history_size=len(h))

def audit(out,raw,content):
    if not isinstance(content,str):raise ValueError('Expected original model text')
    result=inspect(content,raw['question_info'],raw['history_info'],out['positions'])
    return dict(id=out['id'],protocol=out['protocol'],diagnosis=out['prediction'],
                strategy=out['strategy'],content=content,checks=result)

class Harness:
    def __init__(self,bundle):
        b=Path(bundle)
        if binding(b)!=read(b/'binding.json'):raise ValueError('Release integrity or environment mismatch')
        self.protocol=sha(b/'binding.json')
        self.paths=read(b/'paths.json')
        self.model=joblib.load(b/'model.joblib')
        self.diagnosis=joblib.load(b/'diagnosis.joblib')
    def predict(self,row,answer=None):
        raw=validate(row)
        with threadpool_limits(1):
            r=prepare(raw,self.paths)
            result=build(r,choose(features(r),self.model),diagnose(r['v'],self.diagnosis),self.paths,self.protocol)
        if answer is not None:
            if getattr(answer,'protocol',None)!=self.protocol:raise ValueError('Mismatched prompt profile')
            a=answer(result['public'])
            result['response']=audit(result,raw,a if isinstance(a,str) else a['content'])
        return result
    def check(self,row,prediction):
        raw=validate(row)
        out=self.predict(raw)
        for k in ['id','protocol','public']:
            if prediction[k]!=out[k]:raise ValueError('Input/response mismatch: '+k)
        return audit(out,raw,prediction['content'])

def main():
    p=argparse.ArgumentParser()
    for k in ('bundle','input','output','base','adapter','responses'):
        p.add_argument('--'+k,type=Path,required=k in ('bundle','input','output'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    if bool(a.base)!=bool(a.adapter) or (a.responses and a.base):p.error('Use either base plus adapter or recorded responses')
    h=Harness(a.bundle);answer=None
    if a.base:
        if read(a.adapter/'harness.json')['protocol']!=h.protocol:raise ValueError('Adapter does not match this release')
        answer=writer(a.base,a.adapter,a.device);answer.protocol=h.protocol
    with a.input.open(encoding='utf8') as src,a.output.open('x',encoding='utf8') as dst:
        if a.responses:
            with a.responses.open(encoding='utf8') as pred:
                for row,record in zip(src,pred,strict=True):
                    print(json.dumps(h.check(json.loads(row),json.loads(record)),ensure_ascii=False),file=dst)
        else:
            for row in src:
                print(json.dumps(h.predict(json.loads(row),answer),ensure_ascii=False),file=dst)
if __name__=='__main__':main()
