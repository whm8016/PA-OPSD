"""New training-side pedagogical scores on checked on-policy texts, no training labels here."""
from . import ped as p
from .freeze import BASE,PRIOR,PACK,Path,read,sha,load,digest,write,save,verify,sys
import torch,os,time

SW=BASE.parent/'tutor_switch_20261216_r1'
def samples():
    src=SW/'input01'
    assert all(sha(Path(k))==v for k,v in load(src/'lock.json').items())
    rows=read(src/'train.jsonl')
    dev=read(PACK/'public.jsonl')
    tt={r['id']:r for r in read(PACK/'train.jsonl')}
    assert len(rows)==231 and len({z['q'] for z in rows})==77 and len({z['id'] for z in rows})==77
    assert not {z['q'] for z in rows}&{z['public'][1]['content'].splitlines()[1][1:-1] for z in dev}
    assert not {z['id'].split('||')[0] for z in rows}&{z['id'].split('||')[0] for z in dev}
    for j,z in enumerate(rows):
        assert z['i']==j//3 and int(z['arm'])==j%3 and z['id']==rows[j-j%3]['id']
        assert tt[z['id']]['public'][1]['content']==z['public'] and z['text'] in tt[z['id']]['texts']
        z['question']=z['public'].split('\n知识点:')[0].split('\n',2)[2]
        assert z['question'].strip().replace('$','')==z['stem'] and z['text'].strip() and 'image_' not in z['question']
    assert len({z['stem'] for z in rows})==74
    assert not {z['stem'] for z in rows}&{z['public'][1]['content'].split('\n知识点:')[0].split('\n',2)[2].strip().replace('$','') for z in dev}
    return rows
def files():
    return {str(f):sha(f) for f in (Path(__file__),Path(p.__file__),BASE/'自然偏好校准.md',BASE/'ped02/done.json',
              SW/'input01/lock.json',SW/'input01/train.jsonl',PACK/'public.jsonl',PACK/'train.jsonl')}

@torch.inference_mode()
def run(out):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['HF_HUB_OFFLINE']=='1'
    out.mkdir()
    cfg=load(BASE/'ped02/config.json')
    assert verify(BASE/'ped02')['signature']==cfg['signature']
    torch.set_num_threads(cfg['threads'])
    rows=samples()
    lock=files()
    tok=p.AutoTokenizer.from_pretrained(p.MODEL,local_files_only=True)
    for f,v in cfg['files'].items():
        with (p.MODEL/f).open('rb') as fp:assert p.hashlib.file_digest(fp,'sha256').hexdigest()==v
    model=p.weights()
    assert p.signature(model)==cfg['signature']
    save(out/'config.json',dict(files=lock,config=cfg,api=0,updates=0))
    def forward(x):
        y=model(input_ids=torch.tensor([x]),output_hidden_states=True)
        val=y.logits.item()
        assert val==model.score(y.hidden_states[-1])[0,-1,0].item()
        return val
    pilot=[]
    for z in rows[:6]:
        ids=tok.apply_chat_template(p.fed(z,z['text']),tokenize=True,return_dict=False)
        pilot.append(dict(ids=ids,value=forward(ids)))
    save(out/'replay.json',pilot)
    print('pilot',len(pilot),flush=True)
    t0=time.monotonic()
    with (out/'rows.jsonl').open('x',encoding='utf8') as f:
        for j,z in enumerate(rows):
            msg=p.fed(z,z['text'])
            ids=tok.apply_chat_template(msg,tokenize=True,return_dict=False)
            assert tok.decode(ids)==tok.apply_chat_template(msg,tokenize=False)
            assert 151643 not in ids and ids[-1]==198 and len(ids)<32768
            val=model(input_ids=torch.tensor([ids])).logits.item()
            if j<6:assert pilot[j]==dict(ids=ids,value=val)
            r=dict(i=z['i'],arm=z['arm'],id=z['id'],q=z['q'],digest=digest(z['text']),tokens=ids,ped=val)
            print(p.json.dumps(r,allow_nan=False),file=f,flush=True)
            if j%25==0:print(j+1,round(time.monotonic()-t0,2),flush=True)
    assert p.signature(model)==cfg['signature'] and files()==lock
    save(out/'done.json',dict(n=len(rows),seconds=time.monotonic()-t0,signature=cfg['signature'],
                               hashes={f.name:sha(f) for f in out.iterdir()}))
    print('done',len(rows))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
