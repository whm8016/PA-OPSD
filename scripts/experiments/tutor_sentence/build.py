"""Reviewed corrections, only inside the 12 training examples."""
from .repair import *
changes={
 384:dict(next='你能从商和有没有余数判断被除数是除数的几倍，再想想两数之和里有几个除数吗？'),
 53:dict(history='在5名同学拍照那道题里，甲只能站两边，有2个位置可选，剩下4人再排。',next='三毛站好后，下一个人还有几个位置可以选？'),
 132:dict(bridge='旧题用同一个未知数表示两人的卡片数，这里也可以用同一个人数表示两种分法中的草莓总数。',next='设有x个小朋友，每人分5个还差1个，实际总数比5x多还是少？'),
 245:dict(history='旧题中两人原来一样多，甲给乙6块，甲少6块、乙多6块，乙就比甲多了12块。',bridge='本题也是一方给出、另一方收到，但给完后姐姐还多3个。',next='把发卡还回去时，姐姐和妹妹各变化几个，两人的差会怎么变？'),
 192:dict(history='旧题中商是49、余数是8，所以被除数等于除数乘49再加8。'),
 277:dict(bridge='这道题也能先写出除法等式，再研究被除数和除数同时扩大时各项的变化。',next='先写出有商4、余数3的等式，再把等式两边都乘10，你能把右边的每一项写出来吗？'),
 7:dict(bridge='旧题是直接多10，本题是比蛋妹的2倍还多6个。')
}
def build(o):
    o.mkdir()
    b=o.parent;d=b/'repair01'
    assert rows(d/'jobs.jsonl')==draft_jobs(b)
    assert read(d/'done.json')['sha']==digest(d/'answers.jsonl')
    assert read(b/'start01/done.json')['sha']['fit.jsonl']==digest(b/'start01/fit.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    count=0
    for t,y,job,v in zip(student(b),rows(b/'start01/fit.jsonl'),draft_jobs(b),rows(d/'answers.jsonl'),strict=True):
        i=t['i'];assert i==v['k'] and v['ok']
        fields=dict(v['value'])
        if i in changes:
            add(o/'edits.jsonl',dict(i=i,old=fields,new=changes[i]))
            fields.update(changes[i])
        mark='做对' if job['old'] in facts(t)[1] else '做错'
        head='小同学，之前的['+job['old']+']你'+mark+'了。'
        assert y['content'].startswith(head)
        segments=[head]+[fields[k] for k in ('history','bridge','next')]
        ids=[tok.encode(x,add_special_tokens=False).ids for x in segments]
        assert ids[0]==y['tokens'][:len(ids[0])]
        labels=sum(ids[1:],[])+[151645]
        assert tok.decode(labels,skip_special_tokens=True)==''.join(segments[1:]) and len(labels)+len(ids[0])<=192
        assert tok.encode(''.join(segments),add_special_tokens=False).ids==ids[0]+labels[:-1]
        roles=[r for r,x in enumerate(ids[1:]) for _ in x]+[2]
        add(o/'examples.jsonl',dict(t,segments=segments,opening=ids[0],target=labels,role=roles))
        count+=len(labels)
    write(o/'manifest.json',dict(count=count,sha=digest(o/'examples.jsonl'),plan=digest(b/'训练对照.md'),raw=digest(b/'start01/fit.jsonl')))
    print(count)
if __name__=='__main__':build(Path(sys.argv[1]))
