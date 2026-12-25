"""Bounded math reordering of a learned shortlist. No gold inputs."""
import re,math
from .rank_harness import build as build_initial,evidence
from .rank_v3 import stem
from .live import fields
from ..study_cards.content_opsd import messages
import json

# Each pattern group requires all clauses. A match is a cue, not a guarantee.
REL={
 '等腰三角形底角与顶角':('等腰三角形','底角','顶角'),
 '多边形内角和':('边形','内角和'),
 '带余除法':('除以|被除数|除数','余|商'),
 '乘法分配律':(r'\\times.*[+-]|[+-].*\\times','计算|简便|巧算'),
 '和差求两数':('一共|共有|共N|和是|和为|年龄和|总和','比.{0,12}[多少大小]|相差|差是|差为'),
 '两类数量与总量':('鸡|兔|汽车|摩托车|自行车','轮|腿|脚','共|合计'),
 '和倍或差倍':('倍','共|总|和是|差是|相差'),
 '年龄变化':('年龄|岁','现在|今年|当|年前|年后'),
 '路线计数':('走法|路线|条路|道路','几|种|条'),
 '面积单位':('面积','平方'),
 '求周长':('周长','长方形|正方形|图形|边长'),
 '盈亏分配':('每','多出|剩|余','缺|少|不够|差'),
 '数位误写':('看错|写错|多写|少写|漏写|看成|抄错','数|位'),
 '分数通分':('分数|分子|分母','通分|公分母'),
 '数表规律':('连续自然数|连续的自然数','表|排列|规律'),
 '等式填运算符':('填|插入','运算符|算符|符号|等式成立'),
 '方阵计数':('方阵|正方形','最外层|最内层'),
}
def cues(text):
    s=stem(text)
    return {k for k,patterns in REL.items() if all(re.search(p,s) for p in patterns)}

def enrich(r,ranking):
    q=cues(r['now']);idx={v['pos']:i for i,v in enumerate(r['pool'])}
    records=[]
    for t in ranking:
        v=r['x'][idx[t['pos']]]
        same=sorted(q&cues(r['h'][t['pos']-1]))
        # Require either a named transfer cue or strong normalized stem agreement.
        level=2 if same or max(v[33],v[1])>=.24 else 1 if v[29] or v[27] or v[30] or v[32] or v[33]>=.1 else 0
        records.append(dict(**t,level=level,cues=same))
    return records

def rerank(candidates):
    if not candidates:return []
    first=candidates[0]
    if not first['level']:
        for k,item in enumerate(candidates[1:],1):
            if item['level']==2 and item['p']>=.25*first['p']:
                return [item]+candidates[:k]+candidates[k+1:]
    return list(candidates)

def select(candidates,threshold):
    if len(candidates)<2:return candidates
    return candidates[:1+int(candidates[1]['p']>=threshold)]

def final_card(r,ranking,pred,paths,protocol,rule):
    scored=enrich(r,ranking)
    if rule['reorder']:scored=rerank(scored)
    main=select(scored,rule['threshold'])
    z=build_initial(r,main,pred,paths,protocol)
    z['ranking']=scored
    text=z['public'][1]['content']
    c=json.loads(text.split('学情记录\n')[1].splitlines()[0])
    c['主选题核对提示']=[('可核对'+ '、'.join(t['cues'])) if t['cues'] else
        ('题面较相似，需确认步骤' if t['level']==2 else '需核对具体解题步骤' if t['level']==1 else '关联较弱，无具体共同步骤就跳过') for t in main]
    z['public'][1]=messages(r['now'],dict(prediction=pred,card=c))[1]
    return z
