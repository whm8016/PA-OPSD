"""Run after paired_sft_pack. Verify equality on the ACTUAL input sent to the trainer."""
from pathlib import Path
import csv,sys,json,hashlib,traceback
from collections import Counter
from contextlib import redirect_stdout
def stream(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
def obj(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def card(t):return json.loads(t['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])
def same(a,b):return Counter(a)==Counter(b) and len(set(a))==len(a)
def write(path,headers,records):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(records)
def indexed(path):
    items=stream(path);idx={t['id']:t for t in items}
    assert len(idx)==len(items)
    return idx
def ids(items):return '、'.join(str(k) for k in items) or '无'
def status(t):
    if t['event_exact']:return '一致'
    return '选错' if t['missing'] and t['extra'] else ('漏选' if t['missing'] else '多选')
def run(root,out):
    pack=root/'pack01/paired'
    old=root.parent/'live_harness_20261222_r1/pack02/retain'
    audit=root/'audit'
    files=[pack/'sft420.jsonl',pack/'dev.jsonl',pack/'runner.py',pack/'manifest.json',audit/'gate02_fit/checks.jsonl',
       audit/'gate02_oof/checks.jsonl',audit/'expert_dev02/checks.jsonl',old/'sft420.jsonl',root/'gate02/train_public.jsonl',
       root/'gate02/dev.jsonl',audit/'orig_fit01/checks.jsonl',Path(__file__)]
    save(out/'config.json',dict(inputs={str(p):sha(p) for p in files},api=0,gpu=0))
    train,dev=map(indexed,files[:2]);fit,held,expert,prior,initial,release,raw=map(indexed,files[4:11])
    pins=obj(pack/'manifest.json')['hashes']
    assert all(sha(pack/(k+'.jsonl'))==v for k,v in pins.items())
    assert sha(pack/'manifest.json') in (pack/'runner.py').read_text(encoding='utf8')
    assert list(train)==list(prior) and set(train)==set(fit)==set(held)==set(initial)==set(raw) and len(train)==420
    assert list(dev)==list(release) and set(dev)==set(expert) and len(dev)==140
    assert not train.keys()&dev.keys()
    save(out/'ids.json',dict(train=list(train),dev=list(dev)))
    rows=[];gen=[];required=0;n=0;hist=Counter()
    for i,(k,t) in enumerate(train.items(),1):
        a,b=fit[k],held[k]
        assert t['content']==prior[k]['content']==a['content']
        assert t['public']==initial[k]['public'] and t['prediction']==initial[k]['prediction']
        c=card(t)
        h=c['可引用历史']
        assert '补充核对记录' not in c and h==a['selected'] and c['原始历史位置']==a['positions']
        g=[v[0] for v in a['records'].values()]
        assert all(len(set(v))==1 for v in a['records'].values())
        assert a['event_exact'] and same(h,g)
        assert not same(h+['[999999]'],g)
        if h:
            assert not same(h[1:],g) and not same(h+[h[0]],g)
            assert not same([h[0].replace('时间: ','时间: 1')]+h[1:],g)
            assert not same([h[0].replace('结果: ','结果: 误标')]+h[1:],g)
        hist[len(g)]+=1
        required+=len(g);n+=b['event_exact']
        rows.append([i,a['i'],'是' if a['panel'] else '否',ids(raw[k]['gold']) if raw[k]['gold'] else '无显式编号',
          ids(a['gold']),ids(a['chosen']),'一致',ids(b['chosen']),status(b),ids(b['missing']),ids(b['extra']),
          t['public'][1]['content'].split('学情记录\n')[0].strip(),'\n\n'.join(h),'\n\n'.join(b['selected']),t['content'],k])
    for i,(k,t) in enumerate(dev.items(),1):
        assert set(t)=={'id','public','prediction'} and t=={z:release[k][z] for z in t}
        b=expert[k]
        gen.append([i,b['i'],ids(b['gold']) if b['gold'] else '无显式编号',ids(b['chosen']),
                    ('一致' if b['exact'] else '不一致') if b['gold'] else '不计分',
                    ids(b['missing']) if b['gold'] else '',ids(b['extra']) if b['gold'] else '',
                    t['public'][1]['content'].split('学情记录\n')[0].strip(),'\n\n'.join(b['selected']),b['content'],k])
    assert n==obj(root/'gate02/summary.json')['oof']['exact'] and required==361
    headers='SFT行 原始池行 固定128 原专家明示题 修订稿应选题 训练内实选题 训练内验收 留出实选题 留出验收 留出漏题 留出多题 当前题 训练所见历史 留出所见历史 实际监督正文 样本键'.split()
    write(out/'训练420逐人对账.csv',headers,rows)
    write(out/'留出未对齐.csv',headers,[t for t in rows if t[8]!='一致'])
    write(out/'开发140原专家逐人对账.csv','开发行 原始池行 原专家明示题 原专家检索器实选题 题号验收 漏题 多题 当前题 检索历史 原专家原文 样本键'.split(),gen)
    result=dict(ok=True,fit=len(rows),contrast=n,required=required,dist=dict(hist),dev=len(gen),order=True,answer_unchanged=True)
    save(out/'status.json',result);print(result)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    root=Path('outputs/pa_opsd/exact_harness_20261222_r1')
    out=root/sys.argv[1];out.mkdir()
    with (out/'run.log').open('x',encoding='utf8') as log,redirect_stdout(log):
        try:run(root,out)
        except BaseException:
            traceback.print_exc(file=log);save(out/'status.json',dict(ok=False));raise
