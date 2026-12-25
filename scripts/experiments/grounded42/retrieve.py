"""Post-hoc training panel. No student feedback labels or dev samples enter retrieval."""
from collections import Counter
from pathlib import Path
import json,re,random,sys
from functools import lru_cache
import numpy as np
from . import R,SRC,read,rows,sha,dump,lines,card,qid,header
from .compare import contrast
from .readout import normalize

PLAN=R/'选旧题约定.md'
DOMAIN={
 '带余除法':r'余数|被除数|除数|商.{0,6}余|商是|商为|除以.+商|÷.{1,9}余',
 '计数路径':r'最短路|最短走|路线|走法|几种.*路|条路|不同的走|几条.*路',
 '排列':r'排成一|站成一|站法|排法|站位',
 '分配':r'分配|分法|分成.+堆|种分|种装法|一种分|不同的装法|放到.*盘',
 '分类计数':r'几种|多少种|种不同|不同的|种[买法走搭]',
 '比较倍数':r'倍|比.{0,9}[多少长短快慢]|相差|多.{0,8}少|少.{0,8}多|同样多|两[个]?数的和',
 '数位变化':r'多写|少写|错写|看错|看成|错看|漏[掉写]|末尾|抄错',
 '转交':r'取出.*放|[送转分]给|给[了出]|从.*[到进]|给.*后|拿出.*给',
 '整除':r'整除|倍数|因数',
 '奇偶':r'奇数|偶数|奇偶|翻[动转过]|正面|反面|[开关]灯',
 '多段路程':r'路程|速度|每分钟|每秒|每小时|相[遇向]|追上|千米|同向而行',
 '底高':r'平行四边形|梯形|对应的高|高.{0,5}垂直|垂直.{0,6}高',
 '周长':r'周长|横剪|竖剪',
 '面积':r'面积|平方厘米|平方米',
 '三角形角':r'三角形|顶角|底角|内角和',
 '对角线':r'菱形|对角线',
 '排队时间':r'理发|等待|排队|加油|等候',
 '格子':r'每行|每列|方格|数回|帐篷|连续黑色|钉子|格子',
 '盈亏':r'每.{1,5}[分装]|[不够差余剩].{0,5}[个张本颗粒块]|还需|不够分',
 '周期':r'星期|周期|重复|按.*规律|依次排',
 '小数':r'小数|四舍五入|去尾|百分位|保留.*位',
 '方程':r'方程|[xX□△☆]\s*[+-=]|符号|等量关系',
}
ATTR={
 '上界':'最大|至多|最多|不超过','下界':'最小|至少|最少|不少于',
 '特殊位置':'只能|必须|不能|最左|最右|不经过|指定','均分':'平均|等分|同样多|一样多|一样大',
 '总量':'共|合计|和是|和为|总数|总和|之和','逆向':'原来|起初|原有|原本|以前',
 '垂直':'垂直|直角','变化':'变成|变为|改变|增加|减少|拉动|扩大|缩小|不变',
 '差':'差|相距|超过|反而','数量':'多少条|多少种|几种|多少个|几条|共有',
}
METHODS=('first','text_card','text_full','math_card','math_full','right_card','right_full','guarded')
COMPARISONS=(('math_full','math_card'),('math_card','right_card'),('math_full','right_full'),
             ('math_full','text_full'),('math_card','text_card'),('math_card','first'),('text_full','text_card'),
             ('guarded','math_full'))

def features(x):
    t=re.sub(r'^(?:填空|单选|多选|判断|解答|计算|问答)\s*[：:]\s*','',normalize(x['body']))
    t=re.sub('图|下图|如图|如下|下面|下列','',t)
    cleaned=re.sub(r'[^一-鿿0-9÷×+\-=<>]','',re.sub(r'\d+(?:\.\d+)?','0',t))
    return dict(raw=cleaned,domain=frozenset(k for k,p in DOMAIN.items() if re.search(p,t)),
                attr=frozenset(k for k,p in ATTR.items() if re.search(p,t)),leaf=frozenset(x['leaves']))

def similarity(a,b):
    same=a&b
    return 2*len(same)/(len(a)+len(b)) if same else 0.

def score(u,v,lex):
    d=similarity(u['domain'],v['domain'])
    t=similarity(u['attr'],v['attr'])
    l=similarity(u['leaf'],v['leaf'])
    return dict(lex=lex,domain=sorted(u['domain']&v['domain']),attr=sorted(u['attr']&v['attr']),
        leaf=sorted(u['leaf']&v['leaf']),semantic=.38*lex+.29*d+.26*l+.07*t,
        admit=bool(l or (d and (lex>=.08 or t>=.5)) or lex>=.33))

def choose(cands,key):
    assert key in METHODS
    recent=sorted(sorted(cands,key=lambda x:int(x['old'])),key=lambda x:x['time'],reverse=True)
    if key.endswith('_card') or key=='first':
        recent=[v for v in recent if v['visible']]
    if key=='first':return min(recent,key=lambda v:v['visible'],default=None)
    if key.startswith('right'):recent=[v for v in recent if v['ok']]
    if key=='guarded':recent=[v for v in recent if v['admit']]
    metric='lex' if key.startswith('text') else 'semantic'
    return max(recent,key=lambda v:v[metric],default=None)

def make(home):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from ..education21 import records as rec
    import sklearn
    home.mkdir()
    ps=rec.inputs()
    file=R/'targets/clean.jsonl'
    assert sha(file)==read(file.with_suffix('.json'))['sha']
    # Restrict loaded fields. No generated response, teaching label, or outcome affects the score.
    pub=[dict(id=t['id'],public=t['public']) for t in rows(file)]
    pool=[];out=[];lookup={};occurrences=Counter()
    for i,(x,p) in enumerate(zip(pub,ps,strict=True),1):
        c=p['cur']
        assert p['sample_id']==x['id'] and c['q']==qid(x)
        choices=p['h']
        assert all(o['t']<c['t'] for o in choices)
        loc={}
        for rank,h in enumerate(card(x)['可引用历史'],1):
            f=rec.fields(h)
            ident=f['qid'],f['date'].isoformat(timespec='microseconds'),int(f['result']=='正确')
            assert ident not in loc
            loc[ident]=rank
        hist=[o for o in choices if o['q']!=c['q'] and o['cluster']!=c['cluster']]
        f=[features(y) for y in [c,*hist]]
        vect=TfidfVectorizer(analyzer='char',ngram_range=(2,4),smooth_idf=True,norm='l2',sublinear_tf=False)
        m=vect.fit_transform([t['raw'] for t in f])
        sims=(m[1:]@m[0].T).toarray().ravel()
        cand=[]
        matched=set()
        for o,ft,lex in zip(hist,f[1:],sims,strict=True):
            vis=loc.get((o['q'],o['t'],o['y']))
            if vis:matched.add(vis)
            obj=dict(i=i,q=c['q'],old=o['q'],visible=vis,j=o['j'],time=o['t'],ok=bool(o['y']),
                     **score(f[0],ft,float(lex)))
            cand.append(obj)
            k=c['q']+'|'+o['q']
            bodies=[normalize(r['body']) for r in (c,o)]
            assert lookup.setdefault(k,bodies)==bodies
        for o in choices:
            if o['cluster']==c['cluster']:
                v=loc.get((o['q'],o['t'],o['y']))
                if v:matched.add(v)
        assert matched==set(loc.values())
        pool.extend(cand)
        qs={k:choose(cand,k) for k in METHODS}
        for k,v in qs.items():
            if not v:continue
            assert v['time']<c['t'] and v['old']!=c['q']
            occurrences[v['q']+'|'+v['old']]+=1
        out.append(dict(i=i,q=c['q'],current=c['t'],raw=len(choices),eligible=len(cand),
                        card=len(loc),card_after=sum(bool(h['visible']) for h in cand),picks=qs))
    assert sum(x['raw'] for x in out)==25329 and len(out)==128 and sum(x['card'] for x in out)==309
    keys=sorted(occurrences)
    random.Random(602012).shuffle(keys)
    masked=[dict(i=i,now=lookup[k][0],old=lookup[k][1]) for i,k in enumerate(keys,1)]
    lines(home/'pool.jsonl',pool);lines(home/'choices.jsonl',out);lines(home/'masked.jsonl',masked)
    dump(home/'key.json',keys)
    proof=dict(program=sha(SRC/'retrieve.py'),rules=sha(PLAN),inputs={f.as_posix():h for f,h in rec.EXPECTED.items()},
               panel=sha(file),sklearn=sklearn.__version__,n=128,pairs=len(keys),possible=len(pool),
               n_selected=sum(occurrences.values()),methods=list(METHODS),
               hashes={p.name:sha(p) for p in home.iterdir()},train=0,forward=0,dev=0,api=0)
    dump(home/'setup.json',proof)
    print('coded panel',len(keys),'masked pairs',len(pool),'events',sum(occurrences.values()),'selections')

def show(home,left,right):
    v=home/'masked.jsonl'
    assert read(home/'setup.json')['hashes'][v.name]==sha(v)
    for t in rows(v)[int(left)-1:int(right)]:
        print(str(t['i'])+' 本 '+t['now']+' 旧 '+t['old'])

def finish(home):
    scores={}
    for f in sorted(home.glob('note*.tsv')):
        for l in f.read_text('utf8').splitlines():
            i,k,r=l.split('\t')
            assert int(i) not in scores and k in ('0','1','2','?') and r.strip()
            scores[int(i)]=dict(mark=k,why=r)
    proof=read(home/'setup.json')
    assert proof['program']==sha(SRC/'retrieve.py') and proof['rules']==sha(PLAN)
    assert all(sha(home/f)==h for f,h in proof['hashes'].items())
    assert sorted(scores)==list(range(1,proof['pairs']+1))
    marks={p.name:sha(p) for p in sorted(home.glob('note*.tsv'))}
    seal=dict(notes=marks,setup=sha(home/'setup.json'))
    if not (home/'lock.json').exists():dump(home/'lock.json',seal)
    assert read(home/'lock.json')==seal
    mapping={k:dict(rank=i,**scores[i]) for i,k in enumerate(read(home/'key.json'),1)}
    out=[]
    for x in rows(home/'choices.jsonl'):
        a={k:None if not u else dict(**u,**mapping[x['q']+'|'+u['old']]) for k,u in x['picks'].items()}
        out.append(dict(i=x['i'],q=x['q'],methods=a))
    assert len(out)==128
    t=home/'judged.jsonl'
    if not t.exists():lines(t,out)
    assert rows(t)==out
    q=[x['q'] for x in out]
    groups={};metrics={};pairs={}
    for k in METHODS:
        v=[x['methods'][k] for x in out]
        mark=[u['mark'] if u else '-' for u in v]
        metrics[k]=np.array([x=='2' for x in mark],float)
        counts=Counter(mark)
        groups[k]=dict(counts=dict(counts),n=len(v),usable=counts['1']+counts['2'],selected=128-counts['-'],
            old_questions=len(set(z['old'] for z in v if z)),
            past_errors=sum(1 for z in v if z and not z['ok']),outside=sum(1 for z in v if z and not z['visible']),
            useful_wrong=sum(1 for z in v if z and z['mark']=='2' and not z['ok']),
            useful_outside=sum(1 for z in v if z and z['mark']=='2' and not z['visible']))
    for a,b in COMPARISONS:
        u=metrics[a];v=metrics[b]
        pairs[a+'-'+b]=dict(**contrast(u,v,q),gains=[i+1 for i in range(128) if u[i]>v[i]],
                losses=[i+1 for i in range(128) if u[i]<v[i]],
                same=sum((x['methods'][a] or {}).get('old')==(x['methods'][b] or {}).get('old') for x in out))
    result=dict(groups=groups,paired=pairs,events=proof['possible'],pairs=proof['pairs'],labels=dict(Counter(t['mark'] for t in scores.values())),
             source=sha(t),lock=sha(home/'lock.json'),code=proof['program'])
    if not (home/'summary.json').exists():dump(home/'summary.json',result)
    assert read(home/'summary.json')==result
    print(groups)
    for k,v in pairs.items():print(k, v['win'],v['loss'],v['mean'],v['ci'])
if __name__=='__main__':
    mode,folder,*args=sys.argv[1:]
    assert folder.isalnum()
    {'make':make,'show':show,'finish':finish}[mode](R/folder,*args)
