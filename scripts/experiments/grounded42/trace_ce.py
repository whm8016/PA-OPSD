"""Read-only audit of original CE on pre-existing 420 runs plus demonstration continuations."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,re,tarfile,hashlib
from . import J,G,R,SRC,TEACHER,START,EOS,rows,read,sha,dump,lines,qid,header,card,fixture
from .references import PATTERN,cited
from ..tutor_harness20.design import ids,encode,tokenizer
from ..education21.records import TRAIN,TABLE,EXPECTED,fields
from ..study_cards.classifier_content import unpack
from ..study_cards.grounded_opd import panel as parser

def origin():
    assert sha(TRAIN)==EXPECTED[TRAIN] and sha(TABLE)==EXPECTED[TABLE]
    d=G/'panel01/inputs'
    v=read(d/'manifest.json')
    for k,h in v['hashes'].items():
        assert sha(d/(k+'.jsonl'))==h
    raw=rows(d/'sft420.jsonl');prep=rows(d/'neutral420.jsonl')
    assert len(raw)==len(prep)==420 and len({x['id'] for x in raw})==420
    tx={x['sample_id']:x for x in rows(TRAIN)}
    old={}
    for x,z in zip(raw,prep,strict=True):
        key=x['id']
        assert z['id']==key and x['public']==z['public']
        original=tx[key];us,hs=unpack(original);t=fields(us)
        assert len(hs)==199 and t['qid']==qid(x)
        assert json.loads(original['messages'][2]['content'])['content']==x['content']
        earlier=defaultdict(set);tied=set()
        for h in hs:
            o=fields(h)
            assert o['date']<=t['date']
            if o['date']==t['date']:tied.add(o['qid'])
            else:earlier[o['qid']].add(o['result'])
        old[key]=dict(q=t['qid'],time=t['date'],prior=earlier,tied=tied)
    assert sha(Path(parser.__file__))==read(G/'bundle.json')['panel']
    return raw,[parser.make(x,y) for x,y in zip(raw,prep,strict=True)],old

def spans(text,data,visible,tok):
    enc=tok.encode(text,add_special_tokens=False)
    off=enc.offsets
    hits=[]
    for m in re.finditer(PATTERN,text):
        ident=m[1] or m[2] or m[3]
        status='current' if ident==data['q'] else 'card' if ident in visible else 'outside_earlier' if ident in data['prior'] else 'concurrent_only' if ident in data['tied'] else 'missing'
        pos=[i for i,(s,e) in enumerate(off) if s<m.end() and e>m.start()]
        assert len(pos)>0 and pos==list(range(pos[0],pos[-1]+1))
        assert m[0] in tok.decode(enc.ids[pos[0]:pos[-1]+1])
        hits.append(dict(q=ident,char=list(m.span()),at=pos,group=status))
    return hits,enc.ids+[EOS]

def stage(tag,folder,fit,old,idx,teacher,source=False):
    tok=tokenizer()
    tr=folder/'rollouts.jsonl';st=folder/'steps.jsonl'
    r=rows(tr);steps=rows(st)
    assert len(steps)*4==len(fit)==len(r)
    rec=[]
    for i,(x,y) in enumerate(zip(fit,r,strict=True)):
        assert x['id']==y['id'] and y['prompt']==encode(x['public'])
        key=x['id'];data=old[key];visible={h.splitlines()[0][1:-1] for h in card(x)['可引用历史']}
        solved={h.splitlines()[0][1:-1] for h in card(x)['可引用历史'] if h.endswith('正确')}
        assert visible<=data['prior'].keys()
        hits,gold=spans(x['content'],data,visible,tok)
        g=y['tokens'] if source else y['gold']
        assert gold==g
        step=steps[i//4]
        assert step['updated'] and step['grad']>0 and step['active_groups']==4
        grad=None if source and i%4 else step['direct_grad'] if source else y['ce_gradient']
        if grad is not None:assert len(grad)==len(gold)
        for h in hits:
            ps=h['at']
            h['card_wrong']=h['group']=='card' and h['q'] not in solved
            h['positive']=sum(grad[l]>0 for l in ps) if grad is not None else None
            h['would_mask']=None if source else sum(1-y['keep'][l] for l in ps)
        mask=None if source else sum(not v for v in y['keep'])
        positive=None if source else sum(w>0 and not k for w,k in zip(grad,y['keep']))
        appendix=None;extra=[]
        if teacher is not None:
            if len(fit)==420:
                assert parser.target_mask(tok.encode(x['content'],add_special_tokens=False).offsets,teacher[i]['spans'])==y['keep']
            msg=teacher[i]['teacher']
            assert teacher[i]['id']==key and y['teacher']==encode(msg)
            appendix=msg[-1]['content'].split('教师备课（不照抄）',1)
            assert len(appendix)==2
            extra=sorted(set(cited(appendix[-1]))-visible-{data['q']})
        rec.append(dict(pool_i=i+1 if len(fit)==420 else None,fit_i=idx.get(key),q=data['q'],tokens=len(gold),
            groups=hits,old_outside=[h['q'] for h in hits if h['group'] in ('concurrent_only','outside_earlier','missing')],
            teacher_outside=extra,mask=mask,mask_grad=positive,log_grad=grad is not None))
    return rec,dict(rollouts=sha(tr),steps=sha(st),teacher=teacher is not None,n=len(rec))

def stats(data):
    z={}
    for key in ['concurrent_only','outside_earlier','missing','current','card','card_wrong','outside','all']:
        def include(t):
            if key=='all':return True
            if key=='card_wrong':return t['card_wrong']
            if key=='outside':return t['group'] in ('concurrent_only','outside_earlier','missing')
            return t['group']==key
        records=[[v for v in row['groups'] if include(v)] for row in data]
        flat=[v for row in records for v in row]
        z[key]=dict(people=sum(bool(r) for r in records),pairs=sum(len(set(v['q'] for v in r)) for r in records),
                instances=len(flat),positions=sum(len(v['at']) for v in flat),
                covered=sum(len(v['at']) for v in flat if v['positive'] is not None),
                nonzero=sum(v['positive'] or 0 for v in flat))
    return dict(n=len(data),targets=sum(r['tokens'] for r in data),references=z,logged_people=sum(x['log_grad'] for x in data),
         teacher_outside=sum(bool(x['teacher_outside']) for x in data),keep0=sum(x['mask'] or 0 for x in data),
         keep0_nonzero=sum(x['mask_grad'] or 0 for x in data))

def main(name):
    out=R/name;out.mkdir()
    originals,priors,older=origin()
    meta=read(G/'bundle.json');assert sha(G/'train.tgz')==meta['sha256']
    with tarfile.open(G/'train.tgz') as z:
        code=z.extractfile('scripts/experiments/study_cards/grounded_opd/run.py').read()
        assert hashlib.sha256(code).hexdigest()==meta['entry']
        assert 'mask = keep.float() if arm == "route" else torch.ones_like(ce)' in code.decode()
    sft=G.parent/'matched420_bupt_20261215_r1/sft420'
    assert sha(sft/'adapter/adapter_model.safetensors')==TEACHER
    assert read(G/'uniform/config.json')['parent']==TEACHER and sha(G/'uniform/adapter/adapter_model.safetensors')==START
    assert read(G/'uniform/config.json')['ids']==read(sft/'config.json')['ids']==[x['id'] for x in originals]
    assert read(G/'uniform/config.json')['entry']==meta['entry'] and read(G/'route/config.json')['entry']==meta['entry']
    idx={k:i for i,k in enumerate(read(R/'plan.json')['fit'],1)}
    scores={};sources={}
    for key,folder,fit,teach in [('sft',sft,originals,None),('uniform',G/'uniform',originals,priors),('route',G/'route',originals,priors),
            ('a',J/'a02/result',rows(J/'a.jsonl'),True),('b',J/'b02/result',rows(J/'b.jsonl'),True),
            ('clean',R/'clean_fit01/result',fixture('clean'),True)]:
        if len(fit)==128:
            assert [x['id'] for x in fit]==list(idx)
            ret=read(folder.parent/'returned.json')
            assert sha(folder/'rollouts.jsonl')==ret['files']['result/rollouts.jsonl']
        data,src=stage(key,folder,fit,older,idx,fit if teach is True else teach,key=='sft')
        lines(out/(key+'.jsonl'),data)
        sources[key]=dict(**src,checked=sha(out/(key+'.jsonl')))
        scores[key]=stats(data)
        if len(data)==420:scores[key+'_fit']=stats([v for v in data if v['fit_i']])
        x=scores[key]
        print(key,x['n'],x['targets'],x['teacher_outside'],x['references']['outside'],x['references']['concurrent_only']['people'])
    assert scores['sft']['targets']==scores['uniform']['targets']==scores['route']['targets']==71794
    assert scores['uniform']['keep0']==scores['uniform']['keep0_nonzero']==scores['route']['keep0']==6927
    assert not scores['route']['keep0_nonzero']
    assert scores['a']['references']['outside']['people']==62 and not scores['clean']['references']['outside']['people']
    assert scores['a']['references']['concurrent_only']['people']==scores['uniform_fit']['references']['concurrent_only']['people']==33
    assert all(not scores[k]['teacher_outside'] for k in ('a','b','clean'))
    dump(out/'stats.json',dict(stages=scores,files=sources,source=sha(TRAIN),model=TEACHER,student=START,program=sha(SRC/'trace_ce.py'),
      archive=meta,train=0,forward=0,dev=0,api=0))
if __name__=='__main__':
    assert sys.argv[1].isalnum()
    main(sys.argv[1])
