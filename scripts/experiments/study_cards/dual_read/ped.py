"""Offline BF16 inference, with identical template to the public pedagogical RM and no solutions."""
from pathlib import Path
import sys,json,os,hashlib,struct,time,mmap,warnings
import torch
from transformers import AutoTokenizer,Qwen2ForSequenceClassification,Qwen2Config
from accelerate import init_empty_weights
from ...math_tutor_opd import score
from ..step_guard.learn import BASE as PRIOR,verify,read,load,save,sha
from ..lesson_rank.pack import write

BASE=PRIOR.parent/'dual_read_20261216_r1'
REV='b1cf3e323398713e10ed88a4dbfa27f4a8f3b8dc'
MODEL=Path.home()/'.cache/huggingface/hub/models--eth-nlped--Qwen2.5-1.5B-pedagogical-rewardmodel/snapshots'/REV
def source():
    result=[]
    files=[BASE/'预案.md',Path(__file__),Path(score.__file__)]
    for name,count in [('encode01',6),('transfer01',4)]:
        d=PRIOR/name/'dev'
        verify(d)
        files+=[d/'done.json']
        rows=[r for r in read(d/'input.jsonl') if not r['image']]
        assert len(rows)==86*count
        for z in rows:
            assert z['steps']!=['']
            result.append(dict(z,group=name))
    return result,{str(f):sha(f) for f in files}

def weights():
    # Map source shards read-only. Convert one tensor at a time, retaining no FP32 copy.
    cfg=Qwen2Config.from_pretrained(MODEL,local_files_only=True)
    assert cfg.num_labels==1 and cfg.pad_token_id==151643
    with init_empty_weights(include_buffers=False):
        model=Qwen2ForSequenceClassification(cfg)
    state={}
    catalog=load(MODEL/'model.safetensors.index.json')['weight_map']
    for f in sorted(set(catalog.values())):
        with (MODEL/f).open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as mapping:
            offset=8+struct.unpack('<Q',mapping[:8])[0]
            header=json.loads(mapping[8:offset])
            for key,z in header.items():
                if key=='__metadata__':continue
                assert z['dtype']=='F32' and key not in state and catalog[key]==f
                a,b=z['data_offsets']
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',message='The given buffer is not writable')
                    state[key]=torch.frombuffer(mapping,dtype=torch.float32,count=(b-a)//4,
                                     offset=offset+a).reshape(z['shape']).to(torch.bfloat16)
    assert set(state)==set(catalog)
    model.load_state_dict(state,strict=True,assign=True)
    model.eval().requires_grad_(False)
    assert not any(p.requires_grad or p.device.type!='cpu' or p.dtype!=torch.bfloat16 for p in model.parameters())
    assert not any(v.is_meta for v in model.buffers())
    return model

def signature(model):
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        h.update(k.encode())
        h.update(memoryview(t.contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()

def fed(z,text):
    return [{'role':'system','content':score.SYSTEM_PROMPT},
            {'role':'user','content':'Problem: '+z['question']+'\nReference Solution: '},
            {'role':'assistant','content':text}]

def raw():
    from ..step_guard.extend import BRIDGE,ARMS
    from ..step_guard.learn import PACK
    pub=read(PACK/'public.jsonl')
    other=[read(BRIDGE/a/'responses.jsonl') for a in ARMS]
    def get(z):
        j,i=z['j'],z['i']
        assert z['id']==pub[j]['id']
        if z['group']=='encode01':s=pub[j]['texts'][i]
        else:
            assert other[i][j]['id']==z['id']
            s=other[i][j]['content']
        assert hashlib.sha256(s.encode()).hexdigest()==z['digest']
        assert [ln for ln in s.splitlines() if ln.strip()]==z['steps']
        return s
    return get

@torch.inference_mode()
def run(out,short):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['HF_HUB_OFFLINE']=='1'
    torch.set_num_threads(10)
    out.mkdir()
    src,code=source()
    if short:src=src[:6]+src[516:520]
    text=raw()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    items=[]
    for z in src:
        msg=fed(z,text(z))
        ids=tok.apply_chat_template(msg,tokenize=True,return_dict=False)
        assert len(ids)<32768 and 151643 not in ids
        assert tok.decode(ids)==tok.apply_chat_template(msg,tokenize=False)
        items.append(dict(group=z['group'],j=z['j'],i=z['i'],digest=z['digest'],tokens=ids))
    write(out/'input.jsonl',items)
    print('items',len(items),flush=True)
    lock={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in MODEL.iterdir() if p.is_file()}
    model=weights()
    key=signature(model)
    cfg=dict(code=code,revision=REV,files=lock,signature=key,dtype='bfloat16',threads=torch.get_num_threads(),api=0,updates=0)
    save(out/'config.json',cfg)
    if not short:
        proof=BASE/'probe01'
        assert verify(proof)['signature']==key and load(proof/'config.json')==cfg
        shortrows=read(proof/'rows.jsonl')
    print('loaded',key,flush=True)
    n=0;t0=time.monotonic()
    with (out/'rows.jsonl').open('x',encoding='utf8') as f:
        for pos,row in enumerate(items):
            x=torch.tensor([row['tokens']])
            check=short or pos==0
            pred=model(input_ids=x,output_hidden_states=check)
            value=pred.logits.item()
            assert torch.isfinite(pred.logits).all()
            if check:
                expected=model.score(pred.hidden_states[-1])[0,-1,0].item()
                assert expected==value
            outrow={k:v for k,v in row.items() if k!='tokens'}
            outrow.update(value=value,count=x.shape[1],last=x[0,-1].item())
            if not short and (pos<6 or 516<=pos<520):
                assert outrow==shortrows[pos if pos<6 else pos-510]
            print(json.dumps(outrow),file=f,flush=True)
            n+=x.shape[1]
            if short or pos%25==0:print(pos+1,n,round(time.monotonic()-t0,2),flush=True)
    assert key==signature(model) and (src,code)==(source() if not short else (src,source()[1]))
    save(out/'done.json',dict(n=len(src),tokens=n,signature=key,sec=time.monotonic()-t0,
                               hashes={p.name:sha(p) for p in out.iterdir()}))
    print('done',n,flush=True)

if __name__=='__main__':
    assert sys.argv[1] in ('short','full')
    run(BASE/sys.argv[2],sys.argv[1]=='short')
