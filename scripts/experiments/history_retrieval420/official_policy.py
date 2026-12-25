"""Select without reading targets. First slot is primary. Second is optional."""
import numpy as np
from scipy.special import softmax
from .live import fields,diagnose,messages,SLOT

def ranking(r,w):
    if not r['pool']:return []
    score=r['x']@w
    prob=softmax(score)
    seen=set()
    items=[]
    for j in np.argsort(-score,kind='stable'):
        v=r['pool'][j]
        if v['q'] in seen:continue
        seen.add(v['q'])
        x=r['x'][j]
        items.append(dict(q=v['q'],pos=v['pos'],p=float(prob[j]),score=float(score[j]),
                          related=bool(x[3] or x[29] or x[30] or x[32] or x[1]>.1)))
        if len(items)==4:break
    return items

def select(order,threshold):
    eligible=[t for t in order if t['related']]
    if not eligible:return []
    return eligible[:1]+[t for t in eligible[1:2] if t['p']>=threshold]

def render(r,picked,pred):
    positions=[t['pos'] for t in picked]
    card=dict(r['card'])
    card[SLOT]=[r['h'][p-1] for p in positions]
    card['与当前题同刻的历史位置']=[p for p in positions if p in r['tied']]
    card['原始历史位置']=positions
    prompt=messages(r['now'],dict(prediction=pred,card=card))
    prompt[0]['content']+='可引用历史按关联度排列，优先第一条，最多举一个相关例子。没有合适例子可不引用。题号和记录位置不向学生展示。同刻记录仅表明顺序，不能断言刚才、用时、熟练程度或解法。'
    return dict(id=r['id'],prediction=pred,public=prompt,positions=positions,
                chosen=[t['q'] for t in picked],prefix=len(r['h']))

def predict(r,w,diag,threshold):
    order=ranking(r,w)
    return dict(**render(r,select(order,threshold),diagnose(r['v'],diag)),trace=order)
