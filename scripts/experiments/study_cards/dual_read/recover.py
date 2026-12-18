"""Recover the authenticated prefix after an allocation failure. Keep the original untouched."""
from . import ped as p
from .ped import BASE,MODEL,torch,Path,load,read,write,sha,save,verify,sys,os,time,json

@torch.inference_mode()
def run(out):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['HF_HUB_OFFLINE']=='1'
    assert os.environ['ONEDNN_PRIMITIVE_CACHE_CAPACITY']=='16'
    torch.set_num_threads(10)
    out.mkdir()
    old=BASE/'ped01'
    cfg=load(old/'config.json')
    assert cfg==load(BASE/'probe01/config.json')
    assert verify(BASE/'probe01')['signature']==cfg['signature']
    src,lock=p.source()
    assert lock==cfg['code'] and len(src)==860
    prev=read(old/'rows.jsonl')
    assert len(prev)==471 and not (old/'done.json').exists()
    pilot=read(BASE/'probe01/rows.jsonl')
    items=read(old/'input.jsonl')
    text=p.raw()
    tok=p.AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    for z,row in zip(src,items,strict=True):
        assert all(row[k]==z[k] for k in ['group','j','i','digest'])
        assert row['tokens']==tok.apply_chat_template(p.fed(z,text(z)),tokenize=True,return_dict=False)
    write(out/'input.jsonl',items)
    for name,h in cfg['files'].items():
        with (MODEL/name).open('rb') as fp:assert p.hashlib.file_digest(fp,'sha256').hexdigest()==h
    model=p.weights()
    assert p.signature(model)==cfg['signature']
    save(out/'config.json',cfg)
    replay=set(range(6))|set(range(0,len(prev),24))|{len(prev)-1}
    save(out/'recovery.json',dict(code=sha(Path(__file__)),old={f.name:sha(f) for f in old.iterdir()},
         cap=16,replay=sorted(replay),n=len(prev),api=0))
    print('loaded',len(replay),flush=True)
    t0=time.monotonic()
    with (out/'rows.jsonl').open('x',encoding='utf8') as f:
        for pos,item in enumerate(items):
            r={k:v for k,v in item.items() if k!='tokens'}
            r.update(count=len(item['tokens']),last=item['tokens'][-1])
            if pos<len(prev):
                r.update(value=prev[pos]['value'])
                assert r==prev[pos]
            if pos>=len(prev) or pos in replay:
                y=model(input_ids=torch.tensor([item['tokens']])).logits.item()
                if pos<len(prev):assert y==r['value']
                r.update(value=y)
            if pos<6 or 516<=pos<520:assert r==pilot[pos if pos<6 else pos-510]
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
            if pos in replay or pos%25==0:print(pos+1,round(time.monotonic()-t0,2),flush=True)
    assert p.signature(model)==cfg['signature']
    save(out/'done.json',dict(n=len(items),signature=cfg['signature'],tokens=sum(len(v['tokens']) for v in items),
                            seconds=time.monotonic()-t0,hashes={f.name:sha(f) for f in out.iterdir()}))
    print('done',len(items))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
