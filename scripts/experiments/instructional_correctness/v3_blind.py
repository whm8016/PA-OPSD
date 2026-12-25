"""Hide scores, labels, training group and teacher for paired review, retaining actual wording."""
from .v3_input import Path,sys,random,get,sha,many,write,save,csv,card,date,event_cards
import re
def prepare(out,fr):
    src=fr/'panel.jsonl';assert sha(src)==get(fr/'status.json')['hashes'][src.name]
    rows=many(src)
    rng=random.Random(20261225);forms=[];keys=[]
    for i in range(1,141):
        two=[x for x in rows if x['arm'] in ('raw','clean') and x['i']==i]
        assert len(two)==2 and two[0]['id']==two[1]['id']
        rng.shuffle(two);x=two[0]
        rec=dict(i=i,current=x['current'],events=event_cards(x['card']),card=x['card'],A=x['reply'],B=two[1]['reply'])
        forms.append(rec);keys.append(dict(i=i,A=x['arm'],B=two[1]['arm']))
    write(out/'review.jsonl',forms);write(out/'key.jsonl',keys)
    for reviewer in ['A','B']:
        order=[(f,slot) for f in forms for slot in ('A','B')]
        rng.shuffle(order)
        with (out/f'blank{reviewer}.csv').open('w',encoding='utf-8-sig',newline='') as file:
            wr=csv.writer(file);wr.writerow('随机编号 当前题 可见记录 首答 历史判断 历史原句 证据位置 用途 数学判断 数学原句 复算 代答 下一步'.split())
            for f,k in order:
                from .prepare import digest,pack
                wr.writerow([digest([f['i'],k])[:12],f['current'],pack(f['card']),f[k]]+['']*9)
    save(out/'status.json',dict(source=sha(src),n=280,hashes={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.jsonl','.csv')},code=sha(Path(__file__))))
    print(len(forms))
def trim(s):
    return re.sub(r'\s+','',re.sub(r'question_\d+-image_\d+','【图】',s.split('知识点:')[0].replace('$$','')))
def show(out,start,end,full=()):
    forms=many(out/'review.jsonl')
    for x in forms[start-1:end]:
        print(x['i'],trim(x['current']))
        for e in x['events']:
            s=e['text'];t=trim(s)
            if not full and len(t)>67:t=t[:38]+'…'+t[-27:]
            sec=int((date(x['current'])-date(s)).total_seconds())
            print(str(e['pos'])+('+' if s.endswith('正确') else '-')+str(sec)+'s',t)
        for k in ['A','B']:print(k,re.sub(r'\s+','',x[k]))
if __name__=='__main__':
    out=Path(sys.argv[1]);prepare(out,out.parent/sys.argv[2])
