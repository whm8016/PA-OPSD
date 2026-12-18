"""Frozen CPU scoring on new candidates. Replay the parent and pilot before streaming."""
from .pack import *
from ..step_guard import encode as enc
from ..dual_read import ped
import torch,time,os,hashlib,json,math

def run(out,kind):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['HF_HUB_OFFLINE']=='1'
    assert os.environ['ONEDNN_PRIMITIVE_CACHE_CAPACITY']=='16'
    torch.set_num_threads(10)
    out.mkdir()
    src=BASE/'pack01'
    assert verify(src)['plan']==sha(BASE/'预案.md')
    rows=read(src/'drafts.jsonl')
    old=read(OLD/'freeze01/choices.jsonl')
    if kind=='math':
        model=enc.reader()
        def sign():
            h=hashlib.sha256()
            for t in list(model.net.parameters())+[model.w,model.b]:
                assert t.device.type=='cpu' and not t.requires_grad
                h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
            return h.hexdigest()
        ref=load(PRIOR/'encode01/config.json')
        assert sha(Path(enc.hf.__file__))==ref['reader']
        key=ref['lock']
        def process(r,check):
            q=r['question'];steps=[s for s in r['text'].splitlines() if s.strip()]
            ids,_,flags=model.prepare(q,'\n'.join(steps),model.tok,'\n')
            assert flags[-1] and ids[-1]==198 and sum(flags)==len(steps)
            _,v,a=model.steps(q,steps,check=check)
            return dict(value=v[-1].item(),tokens=ids,logits=v.tolist(),idx=[j for j,f in enumerate(flags) if f]),a
    else:
        ref=load(OLD/'ped02/config.json')
        assert ref['revision']==ped.REV and sha(Path(ped.__file__))==ref['code'][str(Path(ped.__file__))]
        for name,v in ref['files'].items():
            with (ped.MODEL/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==v
        tok=ped.AutoTokenizer.from_pretrained(ped.MODEL,local_files_only=True)
        model=ped.weights()
        def sign():return ped.signature(model)
        key=ref['signature']
        def process(r,check):
            msg=ped.fed(r,r['text'])
            ids=tok.apply_chat_template(msg,tokenize=True,return_dict=False)
            assert tok.decode(ids)==tok.apply_chat_template(msg,tokenize=False)
            assert ids[-1]==198 and 151643 not in ids and len(ids)<32768
            y=model(input_ids=torch.tensor([ids]),output_hidden_states=check)
            val=y.logits.item()
            if check:assert model.score(y.hidden_states[-1])[0,-1,0].item()==val
            return dict(value=val,tokens=ids),None
    assert key==sign()
    save(out/'config.json',dict(key=key,ref=ref,code=sha(Path(__file__)),data=sha(src/'done.json'),kind=kind,
                         threads=10,cache=16,updates=0,api=0))
    pilot=[];checks=[]
    for r in rows[:7]:
        x,c=process(r,True)
        pilot.append(x);checks.append(c)
    assert pilot[0]['value']==old[1][kind][0]
    save(out/'probe.json',dict(first=pilot,checks=checks))
    print('checked',len(pilot),flush=True)
    t0=time.monotonic();ntok=0
    with (out/'rows.jsonl').open('x',encoding='utf8') as f:
        for j,r in enumerate(rows):
            z,_=process(r,False)
            if j<len(pilot):assert z==pilot[j]
            assert math.isfinite(z['value'])
            ntok+=len(z['tokens'])
            print(json.dumps(dict(j=r['j'],i=r['i'],digest=r['digest'],**z),allow_nan=False),file=f,flush=True)
            if j%25==0:print(j+1,ntok,round(time.monotonic()-t0,2),flush=True)
    assert key==sign() and verify(src)['n']==len(rows)
    save(out/'done.json',dict(n=len(rows),tokens=ntok,key=key,sec=time.monotonic()-t0,hashes={p.name:sha(p) for p in out.iterdir()}))
    print('done',len(rows))
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('math','ped')
    with torch.inference_mode():run(BASE/sys.argv[2],sys.argv[1])
