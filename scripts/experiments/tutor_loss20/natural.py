"""Independent audit of past-event statements in two archived sets of original answers."""
import hashlib
import re
import sys
from collections import Counter
from . import R,O,SRC,read,rows,dump,lines,sha,hidden
from .tables import make

ROOT=O/"tutor_history_claim20_20261220_r1"
PLAN=R/"无编号历史复核.md"


def check_dir(name,base=R,receipt="verified.json"):
    assert re.fullmatch(r'[a-z0-9_]+',name)
    p=base/name
    v=read(p/receipt)
    assert all(sha(p/n)==d for n,d in v['files'].items())
    return p


def rank(pid):
    return hashlib.sha256(("old-history-check-20261220/"+str(pid)).encode("utf-8")).hexdigest()


def draw(deck,cards,n=24):
    by={z["pid"]:z for z in cards}
    assert len(cards)==len(by)==116 and len({str(k) for k in by})==116
    assert len(deck)==len({u["key"] for u in deck})==232
    assert Counter(u["pid"] for u in deck)==Counter({k:2 for k in by})
    chosen=sorted(by,key=rank)[:n]
    actual=[dict(pid=s['pid'],key=s['key'],text=s['text']) for s in deck if s['pid'] in chosen]
    assert len(actual)==2*n
    return [dict(index=i,**u) for i,u in enumerate(actual,1)],[by[k] for k in chosen]


def selection(tag,parent):
    folder=check_dir(parent,ROOT,"frozen.json")
    assert sha(folder/'frozen.json')=='0786a419c099e6b419cc4c2bd809087fc6ea7989e58d3ecaa215937faf64f46d'
    data,context=draw(rows(folder/"blind.jsonl"),rows(folder/"cards.jsonl"))
    dest=R/tag
    dest.mkdir()
    lines(dest/"view.jsonl",data)
    lines(dest/"cards.jsonl",context)
    dump(dest/"verified.json",dict(n=len(data),people=len(context),plan=sha(PLAN),source=parent,
        input=sha(folder/"frozen.json"),code=sha(SRC/"natural.py"),api=0,steps=0,
        files={f.name:sha(f) for f in dest.iterdir()}))
    print(len(data),"texts for",len(context),"people")


def decide(deck,source):
    text=source.splitlines()
    assert len(text)==len(deck)
    result=[]
    for u,r in zip(deck,text,strict=True):
        i,label,quote,why=r.split("\t")
        assert int(i)==u['index'] and label in set('DUVN')
        assert quote.strip() and quote in u['text'] and len(why.strip())>=3
        result.append(dict(index=int(i),key=u['key'],pid=u['pid'],code=label,quote=quote,why=why))
    return result


def lock(tag,parent,label):
    p=check_dir(parent)
    assert (R/label).parent==R and label.endswith('.tsv')
    raw=(R/label).read_text('utf-8').splitlines()
    assert raw[0]=='# '+sha(p/'view.jsonl')
    v=decide(rows(p/'view.jsonl'),'\n'.join(raw[1:]))
    assert len(v)==48
    dest=R/tag
    dest.mkdir()
    lines(dest/"labels.jsonl",v)
    dump(dest/"verified.json",dict(n=len(v),source=parent,labels=sha(R/label),plan=sha(PLAN),input=sha(p/'verified.json'),
        code=sha(SRC/'natural.py'),api=0,steps=0,files={"labels.jsonl":sha(dest/'labels.jsonl')}))
    print(tag,len(v),Counter(d["code"] for d in v))


def consistency(a,b):
    assert len(a)==len(b)>0
    n=len(a)
    mat=[[0,0],[0,0]]
    for u,v in zip(a,b,strict=True):
        mat[int(not u)][int(not v)]+=1
    same=mat[0][0]+mat[1][1]
    pa=same/n
    chance=(sum(a)*sum(b)+(n-sum(a))*(n-sum(b)))/n**2
    return dict(matrix=mat,n=n,same=same,pa=pa,chance=chance,
                kappa=(pa-chance)/(1-chance) if chance<1 else None)

def align(first,second,deck):
    all_rows={s['key']:s for s in first}
    assert len(all_rows)==len(first)==232 and all(type(s['D']) is bool for s in first)
    assert len({s['key'] for s in second})==len(second)==len(deck)==48
    out=[]
    for s,d in zip(second,deck,strict=True):
        z=all_rows[s['key']]
        assert s['key']==d['key'] and s['pid']==z['pid']==d['pid']
        assert s['index']==d['index'] and s['quote'] in d['text']
        assert s['code'] in ('D','U','V','N')
        out.append(dict(i=s['index'],key=s['key'],pid=d['pid'],first=z['D'],second=s['code']=='D',
                        text=d['text'],primary=z,independent=s))
    assert len(Counter(r['pid'] for r in out))==24 and all(v==2 for v in Counter(r['pid'] for r in out).values())
    return out

def compare(tag,primary,other):
    assert re.fullmatch(r'[a-z0-9_]+',primary)
    p=ROOT/primary
    assert sha(p/'lock.json')=='453c4d8bbdfaf21fc91ce3e8a1955a56a39648d2bd8ecf58093aee3a0a91985f'
    ref=read(p/'lock.json')
    assert ref['labels']==sha(p/'labels.jsonl') and all(sha(p/n)==h for n,h in ref['files'].items())
    s=check_dir(other)
    v=read(s/'verified.json')
    sample=check_dir(v['source'])
    w=read(sample/'verified.json')
    assert v['input']==sha(sample/'verified.json') and v['plan']==w['plan']==sha(PLAN)
    core=check_dir(w['source'],ROOT,"frozen.json")
    assert w['input']==ref['deck']==sha(core/'frozen.json')
    original=rows(core/'blind.jsonl')
    selected,cards=draw(original,rows(core/'cards.jsonl'))
    first=rows(p/'labels.jsonl')
    assert [r['key'] for r in first]==[r['key'] for r in original]
    assert selected==rows(sample/'view.jsonl') and cards==rows(sample/'cards.jsonl')
    paired=align(first,rows(s/'labels.jsonl'),selected)
    result=consistency([r['first'] for r in paired],[r['second'] for r in paired])
    result.update(people=len(cards),questions=len({r["qid"] for r in cards}))
    dest=R/tag
    dest.mkdir()
    dump(dest/'summary.json',result)
    lines(dest/'aligned.jsonl',paired)
    lines(dest/'disputed.jsonl',[u for u in paired if u['first']!=u['second']])
    table=[['首判与复读','复读判有','复读未判有'],['首判有',*result['matrix'][0]],['首判未判有',*result['matrix'][1]]]
    k='未定义' if result['kappa'] is None else f"{result['kappa']:.3f}"
    text=['# 旧题说错和缺少证据能否分清','',
          f"在其余 116 人中依照[复读方案](../无编号历史复核.md)固定另 24 人，涉及 {result['questions']} 道当前题。对两组共 48 份稿，独立判断是否有至少一处能被旧题或既往成绩证伪的陈述。主审与复读一致 {result['same']}/48，Cohen κ 为 {k}。", '',
          *make(table),
          '“未判有”包括事实相符、没有具体旧题主张和证据不足。仅有答错记录时说学生用了某一步，一般缺乏依据。明确说那题做对了，才与已知结果相反。两种问题不合并。', '',
          '两次判读来自两个 AI 会话，使用同一规则、同一批历史和原文，可能有共同盲点。原稿的句式也可能暴露组别。每份判定在合并前单独锁定。这里只核对二分类，其他标签定义未强制统一。不能以此代替人类复核或证明所有判断正确。', '',
          '[逐条引文、两份判读和完整原稿](aligned.jsonl) · [匿名材料](../'+v['source']+'/view.jsonl) · [第一份锁定](../../'+ROOT.name+'/'+primary+'/lock.json) · [独立锁定](../'+other+'/verified.json)','']
    (dest/'两次判读.md').write_text('\n'.join(text),'utf8')
    dump(dest/"verified.json",dict(api=0,steps=0,code=sha(SRC/'natural.py'),plan=sha(PLAN),
         first=sha(p/'lock.json'),second=sha(s/'verified.json'),files={q.name:sha(q) for q in dest.iterdir()}))
    print(result)

def main():
    hidden()
    cmd,tag,*args=sys.argv[1:]
    assert re.fullmatch(r'[a-z0-9_]+',tag)
    {"selection":selection,"lock":lock,"compare":compare}[cmd](tag,*args)

if __name__=="__main__":main()
