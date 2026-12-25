"""Public-only harness for training, offline deployment and live student requests."""
import argparse, json, math, re
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
from scipy.special import softmax
from .audit import desc, iou
from .embed import fields, stem
from ..study_cards.harness.features import shared, atoms, ranked
from ..study_cards.harness.learn import matrix
from ..study_cards import router_packet as packet
from ..study_cards.content_opsd import messages, ids
from ..study_cards.content_compare import generate

cc=packet.tb.cc
SLOT="可引用历史"
GROUPS=dict(position=[6,16], time=[5,13,14], outcome=[4,10,11,20,21,22,23],
            structure=list(range(26,35)), tree=[26,27,28], relation=[29,30,31,32,33,34])
NAMES=['tag_iou','literal_iou','op_iou','shared','correct','log_days','reverse_slot',
       'last_tag','tag_cover','literal_cover','tag_correct','literal_correct','tag_literal',
       'tag_recent','literal_recent','kind','last_slot','exact_tag','best_tag','best_literal',
       'best_right_tag','best_right_literal','best_wrong_tag','best_wrong_literal',
       'bm25_top','kc_top','depth','leaf','parent','fine','cue','math_iou','math_hit',
       'masked_literal','math_literal']
RULES=[r'倍少|倍还少',r'倍多|倍还多',r'总数|共.{0,6}人|一共|总共',
       r'看成|看错|多写|少写|漏写|抄错',r'余数|除以.{0,8}余',r'角和',
       r'追及|追上|赶上',r'相向|相遇',r'面积',r'周长',r'垂直|底边|高是',
       r'折扣|折出售',r'扩大|缩小',r'平均',r'最多|最大',r'最少|最小',r'分母|分子']

def strict(row):
    if 'messages' in row:
        if [m['role'] for m in row['messages'][:2]]!=['system','user']:
            raise ValueError('Expected system and user')
        now,h=cc.unpack(row)
    else:
        now,h=row['question_info'],row['history_info']
    cur=fields(now)
    if not cur['qid'] or not cur['date']: raise ValueError('Current item lacks ID or time')
    keep=[]
    for i,t in enumerate(h,1):
        f=fields(t)
        if f['date'] and f['date']<cur['date'] and f['qid'] and f['result'] in ('正确','错误'):
            keep.append((f['date'],i,t))
    keep.sort()
    return now,[e[2] for e in keep],[e[1] for e in keep]

def tree(paths,f):
    tags=set(f['concepts'])
    # Use only routes whose terminal label is in the public prompt.
    return {tuple(p) for p in paths.get(f['qid'],[]) if p and p[-1] in tags}

def profile(t,paths):
    f=fields(t)
    s=stem(t)
    _,detail,cues,bigrams=desc(s,f['concepts'])
    return tree(paths,f),detail,cues,bigrams,{k for k,p in enumerate(RULES) if re.search(p,s)}

def relation(q,b):
    a,d,c,w,m=q
    aa,dd,cc,ww,mm=b
    depth=0
    for i in a:
        for j in aa:
            n=0
            for l,r in zip(i,j):
                if l!=r:break
                n+=1
            depth=max(depth,n)
    return [min(depth/5,1),int(bool(a&aa)),int(bool({x[:-1] for x in a if len(x)>1}&
            {x[:-1] for x in aa if len(x)>1})),int(bool(d&dd)),int(bool(c&cc)),
            iou(m,mm),int(bool(m&mm)),iou(w,ww),iou(w,ww)*iou(m,mm)]

def core(cur,hist):
    # Equivalent to harness.features on the already-filtered prefix.
    raw = {"history_info": hist, "question_info": cur}
    base = ranked(raw, 3)
    c = fields(cur)
    H = list(map(fields, hist))
    if any(h["date"] > c["date"] for h in H):
        raise ValueError("future")
    tags = set(c["concepts"])
    g, ops = atoms(cur)
    N = len(hist)
    freq = Counter(h["qid"] for h in H)
    pool = []
    for i, (s, h) in enumerate(zip(hist, H, strict=True), 1):
        days = (c["date"] - h["date"]).total_seconds() / 86400
        if days <= 0 or h["qid"] == c["qid"] or h["result"] not in ("正确", "错误"):
            continue
        b = set(h["concepts"])
        u, v = atoms(s)
        sim = shared(tags, b)
        lex = shared(g, u)
        right = int(h["result"] == "正确")
        dt = math.log1p(days)
        pool.append(
            {
                "pos": i,
                "q": h["qid"],
                "unique": freq[h["qid"]] == 1,
                "x": [
                    sim,
                    lex,
                    shared(ops, v),
                    int(bool(tags & b)),
                    right,
                    dt,
                    math.log(1 + N - i),
                    int(
                        bool(
                            c["concepts"]
                            and h["concepts"]
                            and c["concepts"][-1] == h["concepts"][-1]
                        )
                    ),
                    len(tags & b) / max(1, len(tags)),
                    len(g & u) / max(1, len(g)),
                    sim * right,
                    lex * right,
                    sim * lex,
                    sim / (1 + days),
                    lex / (1 + days),
                    int(s.splitlines()[1][:2] == cur.splitlines()[1][:2]),
                    int(i == N),
                    int(sim == 1),
                ],
            }
        )
    return pool,matrix(dict(pool=pool,base={k:[t['position'] for t in v] for k,v in base.items()}))

def prepare(row,paths):
    cur,h,indices=strict(row)
    pool,x=core(cur,h)
    a=profile(cur,paths)
    z=np.array([relation(a,profile(h[t['pos']-1],paths)) for t in pool]).reshape(-1,9)
    X=np.column_stack([x,z])
    v,_=packet.router.qp.vector({'messages':[{},dict(content='### INTERACTION HISTORY\n'+'\n\n'.join(h)+'\n\n### CURRENT QUESTION\n'+cur+'\n\n### MEMORY QUERIES\n')]})
    _,card,_=cc.features(cur,h,(np.empty(0),np.empty(0)))
    return dict(id=row.get('sample_id',str(row.get('uid','new'))),now=cur,h=h,indices=indices,
                pool=pool,x=X,v=v,card=card)

def choose(r,weights):
    X=r['x']
    p=r['pool']
    lookup={t:i for i,t in enumerate(r['h'])}
    old=[lookup[t] for t in r['card'][SLOT]]
    options={'old':old,'stats':[],'full':list(range(len(r['h'])))}
    if not p:
        return {**options,**{k:[] for k in [*weights,'rule','one','dynamic','reverse','retain','mix']}},[]
    def pick(score,limit,eligible=None):
        seen=set()
        out=[]
        for j in np.argsort(-score,kind='stable'):
            if eligible is not None and not eligible[j]:continue
            if p[j]['q'] in seen:continue
            seen.add(p[j]['q'])
            out.append(p[j]['pos']-1)
            if len(out)==limit:break
        return out
    mask=(X[:,3]+X[:,30]+X[:,29])>0
    rule=X[:,0]+X[:,33]+.55*X[:,26]+.6*X[:,30]+.4*X[:,31]+.35*X[:,4]+.25*np.exp(-X[:,5])
    options['rule']=pick(rule,3,mask)
    for k,w in weights.items():
        options[k]=pick(X@w,3)
    score=X@weights['rank']
    prob=softmax(score)
    order=pick(score,4,mask)
    by={u['pos']-1:i for i,u in enumerate(p)}
    options['mix']=order[:3]
    options['one']=order[:1]
    options['reverse']=order[:3][::-1]
    options['dynamic']=[i for i in order[:3] if prob[by[i]]>=.15]
    # Preserve all original evidence, allow additions only with a concrete clue.
    seen={fields(r['h'][i])['qid'] for i in old}
    add=[i for i in order if p[by[i]]['q'] not in seen and
         (X[by[i],29] or X[by[i],30] or X[by[i],27])]
    options['retain']=sorted((old+add)[:4],key=lambda i:-score[by[i]] if i in by else math.inf)
    trace=[dict(position=r['indices'][i],qid=p[by[i]]['q'],score=float(score[by[i]]),
                softmax=float(prob[by[i]]),relation=X[by[i],26:].tolist()) for i in order]
    return options,trace

def diagnose(v,model):
    clf,tree,config=model
    basic=clf.predict(np.array([v],dtype=object)).astype(object)
    return str(packet.decide(config,tree,np.array([packet.router.numeric(v)]),basic)[0])

def render(r,indices,label):
    card=dict(r['card'])
    card[SLOT]=[r['h'][i] for i in indices]
    return dict(id=r['id'],prediction=label,public=messages(r['now'],dict(prediction=label,card=card)))

def policy(r,weights,model):
    choices,trace=choose(r,weights)
    return choices,trace,diagnose(r['v'],model)

class Harness:
    def __init__(self,folder):
        from .live_release import verify
        folder=Path(folder)
        if (folder/'release.json').exists() or not (folder/'blind.jsonl').exists():
            verify(folder)
        self.paths=json.loads((folder/'paths.json').read_text(encoding='utf8'))
        self.w=json.loads((folder/'weights.json').read_text(encoding='utf8'))['rank']['weights']
        self.model=joblib.load(folder/'diagnosis.joblib')
    def predict(self,row,arm):
        r=prepare(row,self.paths)
        choices,trace,label=policy(r,dict(rank=self.w),self.model)
        picked=choices[arm]
        return dict(**render(r,picked,label),positions=[r['indices'][i] for i in picked],
                    trace=trace,kept=len(r['h']))

def writer(base,adapter,device):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    if device=='cuda':
        from ..study_cards.content_opsd import baseline
        model=baseline.new_student(base)
        model.load_adapter(adapter,adapter_name='sft',is_trainable=False)
        model.set_adapter('sft')
        model.requires_grad_(False).eval()
    else:
        model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,device_map={'':device})
        model=PeftModel.from_pretrained(model,adapter,is_trainable=False,local_files_only=True).eval()
    @torch.inference_mode()
    def answer(public,limit=192):
        tokens=ids(tok,public)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            output=generate(model,[tokens],tok,max_new_tokens=limit)[0]
        return dict(content=tok.decode(output,skip_special_tokens=True),prompt_tokens=len(tokens),
                    ids=output,limit=limit)
    return answer

def main():
    ap=argparse.ArgumentParser()
    for arg in ('bundle','input','output','base','adapter'):
        ap.add_argument('--'+arg,type=Path,required=arg not in ('base','adapter'))
    ap.add_argument('--arm',default='retain')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--limit',type=int,default=192)
    a=ap.parse_args()
    if bool(a.base)!=bool(a.adapter):ap.error('Specify both model and adapter')
    h=Harness(a.bundle)
    import torch
    torch.set_num_threads(a.threads)
    answer=writer(a.base,a.adapter,a.device) if a.base else None
    with a.output.open('x',encoding='utf8') as sink,a.input.open(encoding='utf8') as src:
        for line in src:
            raw=json.loads(line)
            result=h.predict(raw,a.arm)
            if answer:
                from .live_guard import flags
                result.update(answer(result['public'],a.limit))
                cur,hist=cc.unpack(raw) if 'messages' in raw else (raw['question_info'],raw['history_info'])
                result['checks']=flags(cur,hist,[hist[i-1] for i in result['positions']],result['content'])
            print(json.dumps(result,ensure_ascii=False),file=sink,flush=True)
if __name__=='__main__':main()
