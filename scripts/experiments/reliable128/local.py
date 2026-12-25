"""Evidence-based desk reading frozen separately before inspecting the anonymous labels.
Tags are a single Codex reading of these inputs, not ground truth or a deployable classifier."""
from . import *
from .editor import review_map
import collections

TAG='HPSMVAILN'
def flags(s):
    assert set(s)<=set(TAG+'-'),s
    return ''.join(k for k in TAG if k in s)

def original():
    out={}
    for p in sorted(SRC.glob('audit*.tsv')):
        for s in p.read_text('utf8').splitlines():
            i,x,y,z,u=s.strip().split(' ',4)
            assert int(i) not in out
            out[int(i)]=dict(R0=flags(x),R1=flags(y),T0=flags(z),old=u)
    assert sorted(out)==list(range(1,129))
    return out

# Second read of the initial edit sheets, still without the API labels. Specific issues
# with a student diagram that isn't supplied are separate from false mathematical statements.
FIX={
 19:('V','图中是两个4，未标短线或直角。只问有无标记不算错，但未让孩子读边长，问题不足以支持承诺的分类。'),
 41:('V','若采用有向差可以解释，原句没有说明方向。歧义不算作确定数学错误。'),
 71:('V','把路口数理解为路口标出的数可以成立，若理解为路口个数就错。未明确，不算确定错误。'),
 83:('MI','阶梯图形有图可依；图中的交叉点都可沿右、下到达，不能说有交叉点无法到达。'),
 86:('M','图中BC垂直于线段AF，AF是高而不是四边形的边，问BC垂直于哪条边预设错误。'),
 103:('V','“新除数也乘10”有对新除数再乘一次10的歧义。')
}
R2_WEAK={
 32:'正文只讲新题，没点明旧题为何也先减差量。',
 56:'提到了两种整除，没有解释两种判别的具体差别。',
 57:'旧题与本题都可用方程，但未明确两种表示对应同一量的共同思路。',
 66:'把旧周长题讲成求高，两题共用垂直条件未讲准。',
 117:'提到菱形面积，但没有比较对角线与本题底高关系。',
 125:'把旧题求唯一除数讲成同求最小值，类比不成立。'
}
T2_WEAK={81:'只提旧题分类，未明说辨认等腰后如何转为角度关系。'}
def initial():
    a=original()
    r=review_map()
    past={x['i']:x for x in rows(PREV)}
    assert len(past)==115
    data=[]
    for t in cases():
        i=t['i']; q=t['q']
        if t['source']=='DK':
            assert past[i]['content']==t['R0'] and past[i]['q']==q
        else: assert i not in past
        x=a[i]
        risk,ex=FIX.get(i,(r[i]['flags'],''))
        # N requires one executable, correct step. In 6 the target edge has no adjacent
        # numbered cells. In 19 checking for a right angle still is an executable check.
        x['R2']=flags(risk+('L' if t['link'] and i not in R2_WEAK else '')+('N' if i!=6 else ''))
        x['R2_note']=r[i]['why']+ex+R2_WEAK.get(i,'')
        x['T2']=flags(('M' if q=='2673' else '')+('L' if t['link'] and i not in T2_WEAK else '')+'N')
        x['T2_note']=('原数学提示把所选底的高错配到另一组对边。' if q=='2673' else '已核对数学关系及下一问。')+T2_WEAK.get(i,'')
        data.append(dict(i=i,q=q,source=t['source'],picture=t['picture'],prior=past.get(i,{}).get('procedure'),**x))
    return data

def main():
    d=R/'desk01'
    d.mkdir(exist_ok=True)
    a=initial()
    proof=dict(desk=freeze(d,'initial.jsonl',a),source=sha(R/'source01/cases.jsonl'),inputs=sha(R/'blind1/texts.jsonl'),
           prior=sha(PREV),files={f.name:sha(f) for f in [SRC/'local.py',SRC/'editor.py',*sorted(SRC.glob('*.tsv'))]},
           protocol='Codex 原文阅读 + 题库、原图和算式查对，先于查看本次匿名复核标签，含已知旧例。L/N及边界措辞为主观判读。')
    freeze(d,'manifest.json',proof)
    for arm in ('R0','R1','R2','T0','T2'):
        print(arm,collections.Counter(''.join(v[arm] for v in a)),sum(bool(set('HPS')&set(v[arm])) for v in a))

if __name__=='__main__':main()
