"""Generate paired, supervision-preserving SFT panels and pinned copies of matched420."""
import sys,tarfile,json,hashlib
from .live_gpu import ROOT,read,rows,sha,dump,Path
from .live_data import B,V
from transformers import AutoTokenizer

def lines(p,items):
    with p.open('x',encoding='utf8') as f:
        for x in items: print(json.dumps(x,ensure_ascii=False),file=f)
def build(out):
    model=Path('data/models/qwen2.5-7b-instruct-a09a354')
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    tr=V/'ready01/inputs/sft420.jsonl'
    assert sha(tr)=='25b7eb1404d61ed8ab5aa947af787a385327b490db4c2058901d0ee86c4753f8'
    audit={a['id']:a for a in rows(V/'freeze03/audit.jsonl')}
    src=ROOT/'fit420a'
    assert sha(src/'blind.jsonl')==read(src/'status.json')['predictions']
    dump(out/'config.json',dict(data=sha(tr),labels=sha(V/'freeze03/audit.jsonl'),script=sha(Path(__file__)),source=read(src/'status.json')))
    orig=B/'matched420_bupt_20261215_r1/train.tgz'
    with tarfile.open(orig) as t:
        b=t.extractfile('scripts/experiments/study_cards/plan_a/train.py').read()
    assert hashlib.sha256(b).hexdigest()=='12d50cfa5f7e868dec43da67289a14b1fc8a85bc157964ad3a2602ed4234231b'
    s=b.decode().replace('\r\n','\n')
    def patch(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    patch('"manifest": PACKET_SHA','"manifest": MATCHED_PIN')
    patch('"batch_size": 4','"batch_size": 1')
    patch('range(0, len(dev), 4)','range(0, len(dev), 1)')
    patch('dev[i : i + 4]','dev[i : i + 1]')
    patch('        opt.step()','''        initial = [p.detach().clone() for p in params] if number == 1 else None
        opt.step()
        if initial is not None:
            change = sum((p.detach()-b).float().square().sum().item() for p,b in zip(params,initial)) ** .5
            check(0 < change < float("inf"),"LoRA unchanged")
            stats["lora_delta"] = change
            del initial''')
    patch('    append(out / "steps.jsonl", stats)','    stats["peak"] = torch.cuda.max_memory_allocated()\n    append(out / "steps.jsonl", stats)')
    patch('    reduce_mlp_peak(model, training_only=True)','    reduce_mlp_peak(model, training_only=False)')
    patch('choices=ARMS + MATCHED','choices=("sft420",)')
    # Use the existing pinned package imports on the server.
    patch('from .. import bridge_opd','from scripts.experiments.study_cards import bridge_opd')
    patch('from .. import content_opsd','from scripts.experiments.study_cards import content_opsd')
    patch('from ..content_compare','from scripts.experiments.study_cards.content_compare')
    patch('from . import reward','from scripts.experiments.study_cards.plan_a import reward')
    patch('from .prepare import','from scripts.experiments.study_cards.plan_a.prepare import')
    manifests={}
    for arm in ['old','retain','full']:
        d=out/arm;d.mkdir()
        def get(split):return {x['id']:x for x in rows(src/(split+'_'+arm+'.jsonl'))}
        card=get('train')
        train=[]
        for r in rows(tr):
            t=card[r['id']]
            v=audit[r['id']]
            assert r['content']==v['v2']
            evidence=json.loads(t['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])['可引用历史']
            assert all(a['record'] in evidence for a in v['selected'])
            content=r['content']
            if v['i']==391:
                old='看来我们遇到了一位“新朋友”——多边形的内角和。'
                assert content.count(old)==1
                content=content.replace(old,'这道题考的是多边形的内角和。')
                dump(d/'revision.json',dict(i=391,id=r['id'],original=r['content'],revised=content,
                     reason='Strict prior event 2201. Avoid implying first exposure in any arm.'))
            train.append(dict(t,content=content))
        dev=list(get('dev').values())
        assert len(dev)==140 and len(train)==420
        def common(t):
            msg=t['public'][1]['content']
            return t['id'],t['prediction'],t.get('content'),t['public'][0],msg.split('"可引用历史":')[0],msg.split('\n预测诊断：')[-1]
        if arm=='old':first=list(map(common,train+dev))
        assert list(map(common,train+dev))==first
        lengths=[]
        for r in train+dev:
            msg=tok.apply_chat_template(r['public'],tokenize=False,add_generation_prompt=True)
            p=tok.encode(msg,add_special_tokens=False)
            budget=192
            if 'content' in r:
                z=tok.encode(r['content'],add_special_tokens=False)+[tok.eos_token_id]
                budget=len(z)
                assert tok.encode(msg+r['content']+tok.eos_token,add_special_tokens=False)==p+z
            assert len(p)+budget<=32768
            lengths.append([r['id'],len(p),budget])
        dump(d/'lengths.json',lengths)
        lines(d/'sft420.jsonl',train);lines(d/'dev.jsonl',dev)
        dump(d/'manifest.json',dict(arm=arm,hashes={k:sha(d/(k+'.jsonl')) for k in ('sft420','dev')}))
        code=s.replace('38621e9b2813a16ad89723948519c979c69026e6417cfff6aabdc37022da0736',sha(d/'manifest.json'))
        compile(code,'runner.py','exec')
        (d/'runner.py').write_text(code,encoding='utf8',newline='\n')
        manifests[arm]=dict(code=sha(d/'runner.py'),manifest=sha(d/'manifest.json'),maximum=max(p+n for _,p,n in lengths),budget=sum(r[2] for r in lengths[:420]))
        print(arm,manifests[arm],flush=True)
    dump(out/'verified.json',manifests)
if __name__=='__main__':build(Path(sys.argv[1]))
