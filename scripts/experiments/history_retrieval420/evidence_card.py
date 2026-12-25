"""Public, evidence-preserving LongTutor input with a single locked SFT420 profile."""
import argparse,json,math,re,unicodedata
from collections import Counter
from pathlib import Path
from .live_gpu import read,sha
from .live import fields,tree,cc
from .official_live import Harness as Original
from .aligned_live import validate,GUIDE
from .aligned_claims import inspect as check, _PAST, _DAY, _TIME
from ..study_cards.content_opsd import SYSTEM

VERSION='evidence-card-v1'
SYSTEM_TEXT=SYSTEM+GUIDE+'同一知识路径也不说明解法相同。作答统计用于备课，不推断掌握程度。'
def levels(cur,h,paths):
    f=fields(cur)
    tags=set(f['concepts'])
    target=tree(paths,f)
    parents={p[:-1] for p in target if len(p)>1}
    counts={k:[0,0] for k in ('同一完整路径','仅同父路径','仅标签重合','路径缺失且标签重合')}
    broad=[0,0]
    ranks=[]
    for s in h:
        t=fields(s)
        routes=tree(paths,t)
        shared=bool(tags.intersection(t['concepts']))
        right=int(t['result']=='正确')
        if shared:broad=[broad[0]+right,broad[1]+1]
        if target&routes:k='同一完整路径'
        elif any(len(p)>1 and p[:-1] in parents for p in routes):k='仅同父路径'
        elif shared:k='仅标签重合' if routes and target else '路径缺失且标签重合'
        else:k='无匹配'
        if k in counts:
            counts[k][0]+=right
            counts[k][1]+=1
        ranks.append(k)
    return counts,broad,ranks

def card(x,cur,h,paths,identity):
    slots=list(dict.fromkeys(x['positions']+x['support']))
    # Resolve each history event by source position, not by ID or claimed correctness.
    stats,broad,tiers=levels(cur,h,paths)
    message=x['public'][1]['content']
    before,part=message.split('学情记录\n',1)
    src,end=part.split('\n',1)
    old=json.loads(src)
    if broad!=[old['正确数'],old['相关作答数']]:raise ValueError('History statistics disagree')
    shown=[h[i-1] for i in slots]
    if shown!=old['可引用历史']+old['补充核对记录']:raise ValueError('Evidence mismatch')
    c={'分层统计（每条按最细关系计一次，依次为正确数和作答数）':stats,
       '距最近共享标签作答天数':old['距最近相关作答天数'],
       '可引用历史':shown,'原始历史位置':slots,'对应知识关系':[tiers[i-1] for i in slots],
       '与当前题同刻的历史位置':[i for i in slots if fields(h[i-1])['date']==fields(cur)['date']]}
    pub=[dict(role='system',content=SYSTEM_TEXT),
         dict(role='user',content=before+'学情记录\n'+json.dumps(c,ensure_ascii=False)+'\n'+end)]
    return dict(id=x['id'],public=pub,prediction=x['prediction'],positions=slots,protocol=identity,
                audit=dict(broad=broad,tiers=stats,primary=x['positions']))

# Extra review candidates only. Never treat a nearest match as a fact verdict.
def clean(text):
    t=unicodedata.normalize('NFKC',text).lower()
    t=re.sub(r'question_\d+-image_\d+|\\(?:times|div|frac|text|left|right|cdot)|答对|答错|做对|做错|算对|算错|正确|错误','',t)
    return re.sub(r'[^一-龥a-z0-9]','',t)

def grams(text):
    s=clean(text)
    return {s[i:i+k] for k in (2,3,4) for i in range(len(s)-k+1)}|{'#'+n for n in re.findall(r'\d+',s)}
def suggest(text,cur,h):
    if not h:return []
    stems=[t.split('\n知识点:')[0].split(': ',1)[-1] for t in h]
    documents=[grams(t) for t in stems]
    freq=Counter(w for t in documents for w in t)
    current=grams(cur.split('\n知识点:')[0])
    result=[]
    for sentence in re.split(r'[。！!？?\n；;]',text):
        cue=_PAST.search(sentence)
        if not cue or _DAY.search(sentence) or _TIME.search(sentence) or re.search(r'\[\d+\]|\d+天前',sentence):continue
        query=sentence[cue.start():].split('这次')[0].split('这道题')[0][:92]
        terms=grams(query)
        def weight(w):
            return math.log((1+len(h))/(1+freq[w]))*(.4 if w in current else 1)
        scored=[]
        for pos,doc in enumerate(documents,1):
            if fields(h[pos-1])['qid']==fields(cur)['qid']:continue
            matched=sorted(doc&terms)
            score=sum(weight(w) for w in matched)
            scored.append((score,pos,matched))
        if len(scored)<2:continue
        a,b=sorted(scored,reverse=True)[:2]
        if a[0]>=13 and a[0]>1.6*b[0] and len(a[2])>=4:
            result.append(dict(pos=a[1],q=fields(h[a[1]-1])['qid'],overlap=a[2],scope=query))
    return result

def inspect(text,cur,h,positions):
    result=check(text,cur,h,positions)
    result['review_candidates']=[] if result['links'] or result['explicit'] else suggest(text,cur,h)
    result['requires_review']=bool(result['review_candidates'] or result['verdict'] in ('uncertain','conflict')
                                 or result['outside'] or result['outside_positions'] or result['unsupported_duration'])
    return result

def protocol(folder):
    return dict(profile=VERSION,mode='official',source='sft420',bundle=sha(folder/'release.json'),
                files={name:sha(Path(__file__).with_name(name)) for name in
                ('evidence_card.py','aligned_claims.py','aligned_live.py','live.py')},system=SYSTEM_TEXT)
class Harness:
    def __init__(self,folder):
        self.protocol=protocol(folder)
        if self.protocol!=read(folder/'binding.json'):raise ValueError('Incompatible profile, code, or release')
        self.id=sha(folder/'binding.json')
        self.base=Original(folder)
    def predict(self,row,answer=None):
        raw=validate(row)
        cur,h=raw['question_info'],raw['history_info']
        x=self.base.predict(raw,profile='sft420',mode='official')
        out=card(x,cur,h,self.base.paths,self.id)
        if answer is not None:
            if getattr(answer,'protocol',None)!=self.id:raise ValueError('Adapter profile mismatch')
            r=answer(out['public'])
            out['content']=r if isinstance(r,str) else r['content']
            out['checks']=inspect(out['content'],cur,h,out['positions'])
        return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('bundle','input','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    runner=Harness(a.bundle)
    with a.input.open(encoding='utf8') as src,a.output.open('x',encoding='utf8') as dst:
        for line in src:print(json.dumps(runner.predict(json.loads(line)),ensure_ascii=False),file=dst)
