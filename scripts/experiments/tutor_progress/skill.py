"""Extract candidate temporal words from paired drafts. Reevaluate only on later, disjoint groups."""
import sys,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
from ..tutor_repair.task import read,rows,write,add,digest,date,q,split,H
from .replay import SRC,unpack
from .claims import OLD
from .temporal import ages_from_card,markers,JOIN,NUMBER,SEP

WORDS=('刚才','刚刚','今天','昨天','之前','以前','先前','曾经')
TOKEN=re.compile('|'.join(WORDS))
def scopes(text,ages,when):
    day=datetime.fromisoformat(when)
    for m in TOKEN.finditer(text):
        span=TOKEN.split(SEP.split(text[m.end():],1)[0],1)[0]
        matches=list(NUMBER.finditer(span))
        if not matches or matches[0].start()>14:continue
        if re.search('[，,：:]',span[:matches[0].start()]):continue
        if not all(JOIN.fullmatch(span[u.end():v.start()]) for u,v in zip(matches,matches[1:])):continue
        keys=[v[1] for v in matches]
        if not all(k in ages for k in keys):continue
        gap=[ages[k] for k in keys]
        assert min(gap)>0
        def invalid(hours):
            if m[0] in ('刚才','刚刚'):return hours>24
            if m[0] not in ('今天','昨天'):return False
            from datetime import timedelta
            return (day.date()-(day-timedelta(hours=hours)).date()).days != int(m[0]=='昨天')
        yield dict(at=m.start(),word=m[0],keys=keys,gap=gap,bad=any(map(invalid,gap)),protected=min(gap)<=1)

def apply(text,ages,when,active):
    changes=[]
    for ev in scopes(text,ages,when):
        k=ev['word']
        if ev['bad'] and not ev['protected'] and k in active:
            assert active[k] in WORDS[4:]
            changes.append(dict(**ev,replacement=active[k]))
    result=text
    for e in changes[::-1]:
        i=e['at']
        result=result[:i]+e['replacement']+result[i+2:]
    assert len(result)==len(text) and re.findall(r'\d+',text)==re.findall(r'\d+',result)
    return result,changes
def assign(cards):
    num=Counter(x['current'] for x in cards.values())
    bins=[0]*6
    groups={}
    for key in sorted(num,key=lambda k:(-num[k],hashlib.sha256(('1216/'+k).encode()).hexdigest())):
        group=bins.index(min(bins))
        bins[group]+=num[key]
        groups[key]=group
    return groups
def index():
    gold=SRC.parents[1]/'grounded_opd_bupt_20261215_r1'
    cards={e['id']:e for e in rows(gold/'panel01/train.jsonl')}
    texts={k:{} for k in cards}
    mp={}
    for path,sha in read(OLD/'pairs02/summary.json')['files'].items():
        p=OLD.parent/path
        assert digest(p)==sha
        raw=rows(p)
        assert {e['id'] for e in raw}==cards.keys() and len(raw)==420
        for e in raw:
            key=e['id']
            assert mp.setdefault(key,e['prompt'])==e['prompt']
            texts[key].setdefault(e['response'].removesuffix('<|im_end|>'),path)
    result={}
    raw={e['sample_id']:unpack(e) for e in rows(SRC/'sft_legacy.jsonl')}
    for key,c in cards.items():
        cur,h=raw[key]
        assert cur==split(c)[0] and all(z in h for z in split(c)[1][H])
        counts=Counter(q(z) for z in h)
        age=ages_from_card(c)
        exact={k:v for k,v in age.items() if counts[k]==1}
        result[key]=dict(current=q(cur),when=date(cur),age=age,exact=exact,texts=texts[key])
    return result
def mine(samples,prior):
    for key,v in samples.items():
        mentions=[]
        for text,source in v['texts'].items():
            body,_=apply(text,v['age'],v['when'],prior)
            for e in scopes(body,v['exact'],v['when']):
                mentions.append(dict(**e,source=source,body=body,original=text))
        for e in mentions:
            if not e['bad'] or e['protected']:continue
            for other in mentions:
                if other['word'] not in WORDS[4:] or other['source']==e['source']:continue
                if other['keys']!=e['keys']:continue
                yield dict(id=key,qid=v['current'],a=e,b=other)
def evaluate(samples,config):
    fixed=set();questions=set();damage=0;lost=0;edits=0;count=0
    for key,v in samples.items():
        for text in v['texts']:
            new,changes=apply(text,v['age'],v['when'],config)
            edits+=int(bool(changes))
            def cond(t):
                occ=list(scopes(t,v['exact'],v['when']))
                return {e['at'] for e in occ if e['bad']},{e['at'] for e in occ if e['protected'] and e['word']=='刚才'}
            old,before=cond(text);now,after=cond(new)
            count+=len(old)
            if old-now:fixed.add(key);questions.add(v['current'])
            damage+=len(now-old)
            lost+=len(before-after)
    return dict(people=len(fixed),questions=len(questions),edits=edits,initial=count,damage=damage,lost=lost)
def run(root,out):
    out.mkdir()
    cards=index()
    groups=assign(cards)
    assert len(groups)==112
    write(out/'split.json',{k:dict(q=v['current'],group=groups[v['current']]) for k,v in cards.items()})
    report={}
    for mode in ['live','fixed']:
        pool=defaultdict(dict)
        active={}
        log=[]
        for j in range(3):
            train,gate=[{k:v for k,v in cards.items() if groups[v['current']]==g} for g in (2*j,2*j+1)]
            n=0
            for rec in mine(train,active if mode=='live' else {}):
                add(out/(mode+'_pairs.jsonl'),dict(round=j+1,**rec))
                pool[rec['a']['word'],rec['b']['word']][rec['id']]=rec['qid']
                n+=1
            before=dict(active)
            trial={}
            for (src,dst),support in sorted(pool.items(),key=lambda z:(-len(z[1]),WORDS.index(z[0][1]))):
                if len(support)>=2 and len(set(support.values()))>=2 and src not in active:trial.setdefault(src,dst)
            checks={}
            for word,rep in trial.items():
                ev=evaluate(gate,{word:rep})
                if ev['people']>=3 and ev['questions']>=2 and ev['lost']==ev['damage']==0:active[word]=rep
                checks[word]=ev
            item=dict(round=j+1,before=before,pairs=n,train=len(train),gate=len(gate),
              support={s+' '+d:[len(v),len(set(v.values()))] for (s,d),v in pool.items()},
              trial=trial,checks=checks,active=dict(active),applied=evaluate(gate,active))
            print(mode,j+1,n,trial,active,item['applied'])
            log.append(item)
        report[mode]=log
    write(out/'cycles.json',report)
    test=rows(root/'scope01/all.jsonl')
    val=rows(OLD/'cross01/original.jsonl')
    totals={}
    for mode,cycles in report.items():
        total=Counter()
        for r in test:
            card=val[r['i']-1]
            new,changed=apply(r['body'],ages_from_card(card),date(split(card)[0]),cycles[-1]['active'])
            old=r['events']
            rem={e['at'] for e in changed}
            left=[ref['age'] for e in old if e['at'] not in rem for ref in e['refs'] if ref['age'] is not None]
            total.update(n=1,edited=int(bool(changed)),far=int(any(v>168 for v in left)),remote=int(any(v>24 for v in left)),
                         near_refs=sum(v<=1 for v in left),near=int(any(v<=1 for v in left)),word=int('刚才' in new))
            add(out/(mode+'.jsonl'),dict(row=r['row'],i=r['i'],text=new,changes=changed))
        totals[mode]=total
        print(mode,total)
    write(out/'summary.json',totals)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
