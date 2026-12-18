"""Only official public prompts enter feature extraction. Keep labels in a later stage."""
from ...step_guard.learn import read,load,sha,save,Path,sys,digest,verify
from ...lesson_rank.pack import ROOT,write
from ..experiment import packet,data,src
from ..features import fields
import re,math
import numpy as np

BASE=ROOT/'harness_novelty_20261216_r1'
PUBLIC=ROOT/'harness_public_20261216_r1'
REL=ROOT/'harness_release_20261216_r2'
FIT=ROOT/'harness_paired_20261216_r1'
P='Procedural Error'
T='Transfer Deficit'
C='Conceptual Gap'
R='Recall Failure'
LABELS=(R,C,P,T)
PAT=(r'倍|几倍|扩大|缩小',r'多|少|相差|超过|增加|减少|比',r'商|余数|除数|除以|÷|div',
     r'和|差|积|加|减|乘|[+×−-]',r'速度|小时|分钟|路程|距离|相遇',r'周长|面积|边长|长方|三角|正方|圆',
     r'如果|假设|那么|变化|变成|改为|原来|后来|现在',r'一共|剩|还有|分别|总共|平均|每|共计',
     r'钱|元|角|克|米|千|吨|厘米|箱|人|班|个|只|本',r'分数|小数|百分|frac|%',r'甲|乙|蛋|小明|小红')
def body(s):return s.split('知识点:')[0].split('\n',1)[1].replace('$','').strip()
def form(s):
    text=body(s)
    nums=re.findall(r'\d+(?:\.\d+)?',text)
    a=re.sub(r'\d+(?:\.\d+)?','#',re.sub(r'question_\d+-image_\d+','图',text))
    a=re.sub(r'\s+','',a)
    words={a[i:i+2] for i in range(len(a)-1)}
    ops={k for k,x in enumerate(PAT) if re.search(x,text)}
    size=np.array([math.log1p(len(a)),math.log1p(len(nums)),len(ops),sum('.' in x for x in nums),
             int('image_' in text),int('单选' in text),len(re.findall('[？?。；，]',text))],float)
    return words,ops,size

def public_case(p):
    cur,hist=packet.tb.cc.unpack(dict(sample_id=p['sample_id'],messages=p['messages'][:2]))
    c=fields(cur);tags=set(c['concepts'])
    assert c['qid'] and c['date']
    w,o,s=form(cur);groups=[[],[]];past=[];positions=[[],[]]
    for i,t in enumerate(hist,1):
        h=fields(t)
        assert h['date']<=c['date']
        if h['date']==c['date']:continue
        past.append(t)
        if h['qid']==c['qid'] or h['result'] not in ('正确','错误') or not tags.intersection(h['concepts']):continue
        v,b,a=form(t)
        sim=lambda x,y:len(x&y)/max(1,len(x|y))
        k=int(h['result']=='正确')
        rel=[sim(w,v),sim(o,b),sim(tags,set(h['concepts'])),len(o-b)/max(1,len(o)),
             float(o==b),float(o<=b),float(c['concepts'][-1]==h['concepts'][-1])]
        groups[k].append(np.r_[rel,s-a])
        positions[k].append(i)
    def aggregate(group):
        if not group:return np.zeros(37)
        z=np.array(group)
        return np.r_[1.,np.log1p(len(z)),z[:,:7].max(0),z.mean(0),z[z[:,0].argmax()]]
    fail,ok=map(aggregate,groups)
    def history(items):
        return [-1. if v is None else float(v) for v in packet.tb.offline.history_statistics(items,cur).values()]
    return dict(id=p['sample_id'],qid=c['qid'],stem=body(cur),shape=s.tolist(),hist=history(past),
                full=history(hist),evidence=np.r_[ok,fail,ok-fail].tolist(),positions=positions,
                ties=len(hist)-len(past),n=len(hist))
def run(out):
    out.mkdir()
    assert sha(src/'manifest.json')==load(PUBLIC/'manifest.json')['source']
    data.verify(src)
    raw=[p for n in ['sft_memory_first.jsonl','stage2.jsonl',data.DEV_PROMPTS] for p in read(src/n)]
    orig=read(PUBLIC/'public.jsonl')
    released=read(REL/'public.jsonl')
    assert len(raw)==len(orig)==700 and len(released)==280
    sets=load(FIT/'selection420.json')['folds']
    rows=[]
    for j,(p,v) in enumerate(zip(raw,orig,strict=True)):
        r=public_case(dict(sample_id=p['sample_id'],messages=p['messages'][:2]))
        assert v['id']==r['id'] and v['qid']==r['qid'] and r['full']==[x if x is not None else -1 for x in v['hist']]
        assert set(sum(r['positions'],[]))=={x['pos'] for x in v['pool'] if x['x'][3]}
        assert len(r['evidence'])==111
        if j>=420:
            case=released[j-420]
            assert case['id']==r['id']
            r['base']=case['prediction']
        rows.append(r)
    assert not any(data.overlaps(raw[:420],raw[420:]).values())
    for a,b in sets:assert not any(data.overlaps([raw[i] for i in a],[raw[i] for i in b]).values())
    write(out/'public.jsonl',rows)
    save(out/'folds.json',sets)
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'预案.md'),api=0,n=len(rows),
                           sources={str(f):sha(f) for f in [src/'manifest.json',PUBLIC/'public.jsonl',REL/'public.jsonl',FIT/'selection420.json']},
                           hashes={f.name:sha(f) for f in out.iterdir()}))
    print(len(rows),sum(len(sum(z['positions'],[])) for z in rows))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
