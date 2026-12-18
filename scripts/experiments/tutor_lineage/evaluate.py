"""Offline evidence readout. No judging API and no repaired outputs."""
from pathlib import Path
from collections import Counter,defaultdict
import random,sys,itertools,math,hashlib
from tokenizers import Tokenizer
from .skill import claim,select,examples
from .check import receipt
from ..tutor_repair.task import rows,read,write,add,digest,facts,q,split,H
from ..tutor_handoff.pack import ROOT

MODELS=['parent','live3','frozen3','once3','plain3']
def tokenizer():
    return Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')

def trace(t,gen,tok,limit=192):
    assert t['id']==gen['id'] and t['prompt']==gen['prompt'] and t['prediction']==gen['prediction']
    ids=gen['tokens']
    assert len(ids)<=limit and tok.decode(ids,skip_special_tokens=True)==gen['content']
    return dict(i=t['i'],id=t['id'],current=facts(t)[0],n=len(ids),limit=len(ids)==limit,
                **claim(t,tok.decode(ids[:48],skip_special_tokens=True)))

def evaluate_pairs(pairs,reads,repeat=False):
    result=[]
    for j,p in enumerate(pairs):
        a,b=(reads[2*j],reads[2*j+1]) if repeat else (reads[p['no']-1],reads[p['yes']-1])
        assert a['i']==p['no'] and b['i']==p['yes'] and a['current']==b['current']==p['current']
        loose=a['ok'] and b['ok']
        on=a['h']==b['h']==p['h']
        result.append(dict(**p,strict=int(loose and on),loose=int(loose),both=int(on),
                      same_praise=int(on and a['y']==b['y']==1),
                      no_correct=int(a['ok'] and a['h']==p['h']),yes_correct=int(b['ok'] and b['h']==p['h'])))
    return result

def aggregate(paired):
    by=defaultdict(list)
    for x in paired:by[x['current']].append(x['strict'])
    avg={k:sum(z)/len(z) for k,z in by.items()}
    fresh=[x for x in paired if x['h'] not in ['1366','3812']]
    return dict(n=len(paired),**{s:sum(x[s] for x in paired) for s in ['strict','loose','both','same_praise','no_correct','yes_correct']},
          current=avg,macro=sum(avg.values())/len(avg),fresh_n=len(fresh),fresh=sum(x['strict'] for x in fresh))

def summary(a):
    return dict(n=len(a),ok=sum(v['ok'] for v in a),wrong=sum(v['risk']==5 for v in a),
          other=sum(v['risk']==3 for v in a),unknown=sum(v['risk']==1 for v in a),
          good=sum(v['ok'] and v['y']==1 for v in a),bad=sum(v['ok'] and v['y']==-1 for v in a),
          neg=sum(v['y']==-1 for v in a),no_id=sum(v['h']==None for v in a),
          limit=sum(v['limit'] for v in a))

def diagnosis(out,dev):
    labels={x['sample_id']:x['target']['diagnosis'] for x in rows(ROOT/'gold_evidence_first/inputs_v1/dev_references.jsonl')}
    names=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    assert len(dev)==len(labels)==140
    mat=[[0]*5 for k in names]
    for a in dev:
        val=a['prediction'];key=a['id'];idx=names.index(labels[key])
        mat[idx][names.index(val) if val in names else 4]+=1
        add(out/'diagnosis.jsonl',dict(id=key,truth=labels[key],input=val))
    n=list(map(sum,mat))
    f1=[2*mat[j][j]/max(1,n[j]+sum(r[j] for r in mat)) for j in range(4)]
    write(out/'diagnosis.json',dict(n=n,labels=names,columns=names+['invalid'],matrix=mat,
       recall=[mat[j][j]/n[j] if n[j] else None for j in range(4)],correct=sum(mat[j][j] for j in range(4)),
       macro_f1=sum(f1)/4,api=0,input_only=True))

def audit(out,source,fit,train,pairs,tok):
    first=rows(source/'parent_train.jsonl')
    idx={v[z] for v in pairs for z in ('no','yes')}
    data=[v for v in train if v['i'] in idx]
    for r,t in zip(data,first,strict=True):trace(r,t,tok,48)
    assert len({r['id'] for r in data})==178
    static=[select(data,pairs,first,k) for k in range(3)]
    pool=sum(static,[]);random.Random(1216).shuffle(pool)
    steps=rows(fit/'steps.jsonl')
    assert len(steps)==72
    result={}
    for name in MODELS[1:]:
        arm=name[:-1]
        src=first
        armsteps=[r for r in steps if r['tag'].startswith(arm)]
        assert len(armsteps)==18
        result[arm]=dict(tokens=sum(t['count'] for t in armsteps),rounds=[])
        for k in range(3):
            tag=arm+str(k+1)
            got=read(fit/(tag+'_pairs.json'))
            if arm=='once': expected=pool[k*24:k*24+24]
            elif arm=='frozen': expected=static[k]
            else:expected=select(data,pairs,src,k)
            assert got==expected
            examples_saved=read(fit/(tag+'_examples.json'))
            class Enc:
                def encode(self,s,**kw):return tok.encode(s,**kw).ids
                def decode(self,ids):return tok.decode(ids)
            assert examples_saved==examples(Enc(),data,got)
            rec=read(fit/(tag+'_receipt.json'))
            assert rec['steps']==6*(k+1) and rec['frozen_equal'] and rec['effective']>0
            for j,s in enumerate(armsteps[k*6:k*6+6]):
                xs=examples_saved[j*8:j*8+8]
                assert s['tag']==tag and s['lr']==2e-5 and s['err']<2e-6 and s['grad_norm']>0
                assert s['beta']==(0 if arm=='plain' else .25)
                assert s['batch']==[x['i'] for x in xs]
                for y,loc,g,x in zip(s['labels'],s['loc'],s['direct'],xs,strict=True):
                    assert [t for t in y if t!=-100]==x['target'] and loc==len(y)-len(x['target'])+x['k']
                    assert all(v==0 for v,t in zip(g,y) if t==-100)
            if k<2 and arm in ['live','plain']:
                src=rows(fit/(tag+'_train.jsonl'))
                reads=[trace(v,t,tok,48) for v,t in zip(data,src,strict=True)]
                write(out/(tag+'_train.json'),summary(reads))
            def ids(a):return {(x['current'],x['h'],x['no'],x['yes']) for x in a}
            result[arm]['rounds'].append(dict(tag=tag,overlap=len(ids(got)&ids(static[k])),
               direct_failures=sum(any(x[z]['risk']==5 for z in ['no_read','yes_read']) for x in got),
               collisions=sum(x['collision'] for x in got),effective=rec['effective']))
    assert len({d['tokens'] for d in result.values()})==1
    assert read(fit/'live1_receipt.json')['sha']==read(fit/'frozen1_receipt.json')['sha']
    write(out/'audit.json',result)

def evaluate(out):
    out.mkdir();o=out.parent
    dev=rows(o/'panel01/dev.jsonl')
    pairs=rows(o/'panel01/dev_pairs.jsonl')
    tok=tokenizer()
    source=receipt(o/'capture01',False)
    fit=receipt(o/'fit01')
    assert len(dev)==140
    diagnosis(out,dev)
    audit(out,source,fit,rows(o/'panel01/train.jsonl'),rows(o/'panel01/train_pairs.jsonl'),tok)
    d={}
    allpairs={}
    for model in MODELS:
        f=source if model=='parent' else fit
        g=rows(f/(model+'_dev.jsonl'))
        r=[trace(x,y,tok) for x,y in zip(dev,g,strict=True)]
        a=evaluate_pairs(pairs,r);allpairs[model]=a
        d[model]=dict(**summary(r),pairs=aggregate(a))
        write(out/(model+'_claims.json'),r)
        write(out/(model+'_pairs.json'),a)
        if model!='parent':
            for k in [1,2]:
                tag=model[:-1]+str(k)
                s=rows(f/(tag+'_read.jsonl'))
                rr=[trace(x,y,tok,48) for x,y in zip(dev[:32],s,strict=True)]
                d[tag]=summary(rr)
        else:
            d['parent32']=summary(r[:32])
    write(out/'scores.json',d)
    diff={}
    for m in MODELS:
        if m=='live3':continue
        x=d['live3']['pairs']['current'];y=d[m]['pairs']['current']
        delta=[x[i]-y[i] for i in sorted(x)]
        observed=abs(sum(delta))
        p=sum(abs(sum(a*b for a,b in zip(delta,s)))>=observed-1e-10 for s in itertools.product([-1,1],repeat=len(x)))/2**len(x)
        diff[m]=dict(deltas=delta,keys=sorted(x),macro_delta=sum(delta)/len(x),two_sided_signflip=p)
    write(out/'diff.json',diff)
    for k in MODELS:print(k,d[k])

if __name__=='__main__':evaluate(Path(sys.argv[1]))
