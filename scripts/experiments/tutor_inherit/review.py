"""Bind hand-checked feedback to newly generated, unaltered train trajectories."""
from pathlib import Path
import sys,os
from tokenizers import Tokenizer
from ..tutor_repair.task import read,write,add,rows,digest,split,H,q,date
from .pack import TRAIN
FIXES=[
(2,'2678','这道题其实也是一样的道理','我们把公式拆开看：','你一定能做对的！',
'小同学，你做对了[2678]里求最大被除数的题。还记得被除数、除数、商和余数有什么关系吗？',
'旧题只有答对记录，没有展示列式，不能说学生准确写过公式。保留两条关系式与代入提示。'),
(20,'1830','如果一个数能被3整除','如果一个数能被3整除','总和也必须是3的倍数。',
'小同学，一周前你做对了[1830]，那道题跟奇偶性有关。这次要判断能否被3整除。你还记得应该看各位数字的什么特点吗？',
'时间相隔约7天。原稿称刚才，还断言使用特定规律并曾讨论整除。保留3的整除判据，后续未审部分不监督。')]
def run(out):
    out.mkdir();root=out.parent;src=root/'capture01/result';panel=root/'panel01'
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    assert read(root/'capture01/returned.json')['rc']=='0' and read(src/'done.json')['updates']==0
    assert all(digest(src/k)==v for k,v in read(src/'done.json')['hashes'].items())
    for key in ('train','dev'):
        assert digest(panel/(key+'.jsonl'))==read(panel/'manifest.json')['files'][key+'.jsonl']
        (out/(key+'.jsonl')).write_bytes((panel/(key+'.jsonl')).read_bytes())
    cases={t['i']:t for t in rows(panel/'train.jsonl')}
    raw={t['id']:t for t in rows(src/'before_train.jsonl')}
    for i,ref,anchor,start,end,fix,why in FIXES:
        r=cases[i];a=raw[r['id']];original=a['content']
        now,card,_=split(r)
        evidence=[v for v in card[H] if q(v)==ref]
        assert len(evidence)==1 and evidence[0].endswith('正确') and date(evidence[0])<date(now)
        assert r['prompt']==a['prompt'] and anchor in original and original.count(start)==original.count(end)==1
        if i==2:fix+=original[original.index(anchor):original.index(start)]
        source=a['tokens']
        decode=lambda j:tok.decode(source[:j],skip_special_tokens=False)
        begin=next(j for j in range(len(source)) if decode(j)==original[:original.index(start)])
        finish=next(j for j in range(begin+1,len(source)+1) if decode(j).startswith(original[:original.index(end)+len(end)]))
        suffix=tok.decode(source[begin:finish],skip_special_tokens=False)
        assert suffix.rstrip()==original[original.index(start):original.index(end)+len(end)]
        assert start in suffix
        oldtext=original[:original.index(start)]+suffix
        newtext=fix+suffix
        enc=lambda t:tok.encode(t,add_special_tokens=False).ids
        old=source[:finish];new=enc(fix)+source[begin:finish]
        assert tok.decode(old)==oldtext and tok.decode(new)==newtext
        l=0
        while old[l]==new[l]:l+=1
        n=finish-begin
        assert old[-n:]==new[-n:]==source[begin:finish]
        assert l<min(len(old),len(new))-n
        record=dict(i=i,id=r['id'],q=r['q'],prompt=r['prompt'],original=original,corrected=newtext,suffix=suffix,
            old=old,new=new,start=l,old_start=len(old)-n,new_start=len(new)-n,why=why,history=evidence[0])
        add(out/'feedback.jsonl',record)
        print(i,l,len(new)-n-l,n)
    write(out/'manifest.json',dict(lr=2e-6,entry=digest(Path(__file__)),plan=digest(root/'短批约定.md'),capture_sha=digest(src/'before_train.jsonl'),
        files={f.name:digest(f) for f in out.glob('*.jsonl')}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
