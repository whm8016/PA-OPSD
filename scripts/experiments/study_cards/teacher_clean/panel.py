"""Fresh students, frozen classroom feedback teacher. No training."""
from ..teacher420.panel import (base,root as prev,pack,raw,pk,it,pin,src,fields,read,
    dump,obj,line,sha,snip,tokenizer,prompt,diagnosis)
from pathlib import Path
import re,sys,json,random,shutil
from collections import defaultdict,Counter
here=Path(__file__).resolve().parent
root=base/'teacher_clean_20261219_r1'
tp=base/'transfer420_20261219_r1/build03/teacher_only'
orig=base/'plan_a_20261215_r1/inputs'
fp=orig/'epi420.jsonl'
rp=orig/'review420.jsonl'
tp0=prev/'plan02/cases.jsonl'
seen={x['row'] for x in read(tp0)}
rv=read(rp)
tr=read(tp/'train420.jsonl')
rel={(x['old'],x['current']):x for x in read(tp/'pairs.jsonl')}
epi={v['id']:v for v in read(fp)}
arms='CEONM'
stress=[7,50,263,42,154,121]
def select():
    rng=random.Random(42)
    assert len(tr)==len(rv)==len(epi)==len(raw)==420
    rows=[]
    pools={}
    for yes,n in [(True,32),(False,16)]:
        byq=defaultdict(list)
        for i,x in enumerate(tr,1):
            o=rv[i-1]['target'];b=x['current'];a=x['selected'];e=epi[x['sample_id']]
            assert x['row']==i and e['id']==raw[i-1]['sample_id']==rv[i-1]['id']
            if i in seen or bool(a)!=yes: continue
            if any(it[z]['images'] or it[z]['blocked'] or it[z]['warning'] for z in (a,b,o) if z) or 'image' in str(e['public']).lower():continue
            byq[b].append(i)
        qs=sorted(byq);rng.shuffle(qs)
        for q in qs:rng.shuffle(byq[q])
        pools[str(yes)]=dict(byq)
        order=[byq[q][j] for j in range(420) for q in qs if j<len(byq[q])]
        assert len(order)>=n
        rows.extend(order[:n])
    return rows,pools
def noid(t):
    return re.sub(r'^\[\d+\]\n','',t)
generic=['两题可从数量关系入手，先辨认已知量和所求量。','读清题意，区分题目给出的信息和需要自己推出来的信息。','对照两次的条件，找出可借用的一步和需要调整的一步。','比较题目时，留心每个数量在各自题中的含义。','把注意力放在本题的条件上。','想想两道题之间有哪些联系。','这次按本题的要求来思考。','注意题意。','核对条件。']
import itertools
def pad(target):
    return min(neutral,key=lambda s:abs(len(tokenizer().encode(s).ids)-len(tokenizer().encode(target).ids)))
neutral=[''.join(v) for n in range(1,5) for v in itertools.combinations(generic,n) if len(''.join(v))>16]
def make(i):
    x=tr[i-1];b=x['current'];a=x['selected'];o=rv[i-1]['target'];e=epi[x['sample_id']];r=pk[e['id']]
    assert e['public']==r['public'] and e['prediction']==r['prediction']
    h,cur=raw[i-1]['messages'][1]['content'].split("### INTERACTION HISTORY\n")[1].split("### CURRENT QUESTION\n")
    hs=re.split(r"\n\n(?=\[\d+\]\n)",h.strip())
    cf=fields(cur.split('### MEMORY QUERIES')[0].strip())
    assert cf['qid']==b and len(hs)==199
    u=e['public'][1]['content']
    left,rest=u.split('\n学情记录\n');part,tail=rest.split('\n预测诊断：')
    card=json.loads(part)
    pair=rel[a,b] if a else {}
    link=pair['shared']+'。'+pair['delta']+'。' if a else ''
    def event(q):
        if not q:return None
        options=[(f['date'],j) for j,h in enumerate(hs,1) if (f:=fields(h))['qid']==q and f['date']<cf['date'] and f['result']=='正确']
        return max(options)[1]
    def teacher(q,note):
        hist=[noid(hs[event(q)-1])] if q else []
        public='当前题\n'+noid(left[4:])+'\n学情记录\n'+json.dumps(dict(card,可引用历史=hist),ensure_ascii=False)+'\n预测诊断：'+tail
        tip='从做对过的旧题中点明一个具体特点，说明这次能借用哪一步或哪里不同。只谈旧题的情境或关系，不报旧数、不重算旧答案、不猜学生用过的解法。' if q else '只从当前题的具体条件入手，不提过去或其他题。'
        extra='\n教师备课（不照抄）\n数学切入点：'+r['private']+'\n关系提示：'+note+'\n'+tip+'本题的数字、对象和单位只从当前题读取。用亲切的中文对孩子说两三句，最多100字，不写标题、编号或诊断。留出计算，最后只问一个能由条件推出、还没直接给出的问题。'
        return [e['public'][0],dict(role='user',content=public+extra)]
    neutral_note=pad(link) if a else generic[0]
    views=dict(C=e['public'],E=e['teacher'],O=teacher(o,neutral_note if o else ''),N=teacher(a,neutral_note if a else ''),M=teacher(a,link))
    meta=dict(row=i,sample_id=e['id'],qid=b,old=o,new=a,old_event=event(o),new_event=event(a),prediction=e['prediction'],strategy=tail.split("教学策略：")[1].splitlines()[0],relation=link,kind=pair.get('kind','无'),visible=bool(a and hs[event(a)-1] in card['可引用历史']),neutral=neutral_note)
    return meta,views
def build(out):
    assert __debug__ and sha(fp)=='0fa99d7462205f5b895a4a373b69f4057f55de1b6d646f691ff4dd142f516c2b'
    rows,pools=select()
    dump(out/'pools.json',pools)
    tasks=[]
    for i in rows+stress:
        meta,views=make(i);slots={}
        for arm in (arms if i in rows else 'M'):
            chat=views[arm];tokens=prompt(chat)
            alias=next((t['arm'] for t in tasks if t['i']==i and t['prompt']==tokens),arm)
            slots[arm]=alias
            if alias==arm:tasks.append(dict(i=i,arm=arm,chat=chat,prompt=tokens))
        line(out/'cases.jsonl',dict(meta,slots=slots,stress=i in stress))
    assert len(tasks)-len(stress)<=224
    random.Random(42).shuffle(tasks)
    for t in tasks:line(out/'tasks.jsonl',t)
    files=[fp,rp,src,pack,tp0,pin,*sorted(tp.glob('*.jsonl')),here/'panel.py',here/'forward.py',here/'audit.py',here.parent/'teacher420/panel.py']
    for f in files[-4:-1]:shutil.copy2(f,out/f.name)
    dump(out/'plan.json',dict(files={str(f):sha(f) for f in files},tasks=sha(out/'tasks.jsonl'),cases=sha(out/'cases.jsonl'),rows=rows,stress=stress,arms=list(arms),smoke=[rows[0],rows[-1]],n=len(tasks),seed=42,updates=0,cap=224,max_prompt=max(len(t['prompt']) for t in tasks),primary='M-E all; M-N eligible. C public. O/N select target. Student-paired, resample questions 20000 seed 42.'))
    print(rows,len(tasks),Counter(tr[i-1]['current'] for i in rows))

def package(plan, out):
    a = obj(plan / "plan.json")
    assert all(sha(Path(f)) == v for f, v in a["files"].items())
    assert (
        sha(plan / "tasks.jsonl") == a["tasks"]
        and sha(plan / "cases.jsonl") == a["cases"]
    )
    payload = out / "payload"
    payload.mkdir()
    for f in (plan / "tasks.jsonl", here / "forward.py", pin):
        shutil.copy2(f, payload / f.name)
    sources = [
        (
            here.parents[1] / "action_distillation/provenance.py",
            ["digest", "verified_base"],
        ),
        (here.parent / "content_compare.py", ["generate"]),
        (here.parent / "content_opsd.py", ["ids"]),
        (here.parents[1] / "diagnosis_probe/train_official_labels.py", ["new_student"]),
    ]
    py = 'import json,hashlib,torch\nSEED=42\nTARGETS=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")\n'
    for f, n in sources:
        py += snip(f, n)
    compile(py, "original.py", "exec")
    (payload / "original.py").write_text(py, encoding="utf8")
    dump(
        payload / "bind.json",
        dict(
            plan=sha(plan / "plan.json"),
            files={f.name: sha(f) for f in payload.iterdir()},
            sources={f.name: sha(f) for f, _ in sources},
            smoke=a['smoke'], n=a['n'],
        ),
    )
    return payload


def verify(plan, out):
    a = obj(plan / "plan.json")
    proof = obj(out / "payload/bind.json")
    assert proof["plan"] == sha(plan / "plan.json") and all(
        sha(out / "payload" / k) == h for k, h in proof["files"].items()
    )
    assert sha(plan / "tasks.jsonl") == proof["files"]["tasks.jsonl"] == a["tasks"]
    result = out / "result"
    cfg = obj(result / "config.json")
    done = obj(result / "done.json")
    assert (
        cfg["bind"] == sha(out / "payload/bind.json")
        and cfg["trainable"] == done["updates"] == 0
        and cfg["pin"] == obj(pin)
    )
    tok = tokenizer()
    srcs = {(t["i"], t["arm"]): t for t in read(plan / "tasks.jsonl")}
    data = read(result / "responses.jsonl")
    assert len(data) == len(srcs) == len(
        {(x["i"], x["arm"]) for x in data}
    ) == a['n'] and done["sha"] == sha(result / "responses.jsonl")
    for x in data:
        t = srcs[x["i"], x["arm"]]
        assert (
            t["prompt"] == x["prompt"] == prompt(t["chat"]) and len(x["tokens"]) <= 192
        )
        assert tok.decode(x["tokens"], skip_special_tokens=True) == x["content"]
    assert {x["i"] for x in data[:obj(result/'smoke.json')['n']]} == set(a["smoke"])
    dump(out / "diagnosis_smoke.json", diagnosis(plan, a["smoke"]))
    dump(out / "diagnosis.json", diagnosis(plan, a["rows"]))
    summary = dict(
        n=len(data),
        empty=sum(not x["content"].strip() for x in data),
        cap=sum(len(x["tokens"]) == 192 for x in data),
        sha=done["sha"],
        updates=0,
        api=0,
        plan=proof["plan"],
    )
    dump(out / "verified.json", summary)
    print(summary)



if __name__=='__main__':
    out=root/sys.argv[1];out.mkdir();build(out)
    dump(out/'diagnosis.json',diagnosis(out,obj(out/'plan.json')['rows']))
