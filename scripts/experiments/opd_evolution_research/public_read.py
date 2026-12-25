"""Rejoin all deployed outputs, including blanks, against the immutable release."""
from .common import *
from .endpoint import measure
from .matrix import views
from collections import Counter,defaultdict
import re
def audit(doc,cards,current=None):
    refs=re.findall(r'[\[【](\d+)[\]】]',doc)
    ids={a['q'] for a in cards}
    return dict(asked=bool(re.search(r'[?？]',doc)),one_q=len(re.findall(r'[?？]',doc))==1,
        bracket=bool(refs),history_ref=bool(set(refs)&ids),self_ref=current in refs,
        uncited=len([r for r in refs if r not in ids and r!=current])>0,
        mastery='掌握' in doc,n_chars=len(doc),ids=refs)
def run(out,deploy,*stages):
    master=read(use(deploy,'info.json'))
    source=master['source']
    src={x['idx']:x for x in rows(use(deploy,'public.jsonl'))}
    prefix=rows(use(source,'public.jsonl'));ins=rows(use(deploy,'samples.jsonl'))
    gold=rows(use(source,'samples.jsonl'));assert len(gold)==len(src)==len(prefix)==140
    prev=read(use(source,'report.json'))['scores']
    table=defaultdict(dict);raw={};proof={};weights={};stops={}
    for stage in stages:
        e=read(use(stage,'verified.json'))
        assert e['mode']=='full' and e['scope']=='public' and e['teacher_mode'] in ('base','joint')
        p=e['panel'];v=read(use(p,'info.json'))
        assert v['deploy']==deploy and v['origin']==master['public'] and v['n']==e['n']
        for k in ['batch','length','penalty']:assert v[k]==master[k]
        proof[stage]=dict(panel=p,artifact=sha(use(stage,'samples.jsonl')),models=list(e['models']))
        mode=e['teacher_mode']
        assert v.get('teacher_mode','joint')==mode
        if mode=='base':assert list(e['models'])==['origin']
        for a,m in e['models'].items():
            real='base' if mode=='base' else a
            rated=dict(m,mode=mode,disabled=(196 if mode=='base' else 0))
            assert weights.setdefault(real,rated)==rated
        for z in rows(use(stage,'samples.jsonl')):
            i=z['idx'];x=src[i];key='base' if mode=='base' else z['label'];a=z['arm'];d=prefix[i];ref=views(x)[a]
            assert x['q']==z['q']==d['q']==gold[i]['q'] and i+561==z['u']==ins[i]['u']
            assert (z['position'],z['width'],z['batch'])==stops.setdefault(i,(z['position'],z['width'],z['batch']))
            assert z['width']>=max(ins[i]['chars'].values()) and z['offsets'][1]==len(ref['ids'])
            assert z['params']['max_new_tokens']==224 and not z['params']['do_sample'] and z['params']['repetition_penalty']==1
            diag=ref['messages'][1]['content'].split('\n预测诊断：')[-1].splitlines()[0]
            assert diag==gold[i]['original' if a in 'RIF' else 'harness']
            response=z['content']
            text_hash=hashstr(json.dumps(ref['ids']))
            cache=(key,i,text_hash)
            assert raw.setdefault(cache,z['tokens'])==z['tokens'],(key,i,a)
            brief=dict(idx=i,q=x['q'],u=x['u'],id=d['id'],model=key,field=a,route=x['aliases']['J'] if a=='J' else a,
                cluster=ins[i]['cluster'],image=ins[i]['image'],old_overlap=ins[i]['visible_seen'],coded=bool(ins[i]['math']),
                contents=response,prediction=diag,origin=stage,ended=z['ended'],size=len(z['tokens']),
                empty=not response.strip(),input_hash=text_hash,cards=0 if a in 'RI' else 1)
            assert table[key,a].setdefault(i,brief)==brief
    for key in weights:
        if (key,'J') not in table or (key,'X') not in table:continue
        for i,x in src.items():
            own=x['aliases']['J']
            for which,task in {**x['aliases'],'A':'A','B':'B'}.items():
                a='J' if own==task else 'X'
                v=table[key,a][i]
                assert v['input_hash']==hashstr(json.dumps(x['prompts'][task]['ids']))
                row=dict(v,field=which,route=task)
                assert table[key,which].setdefault(i,row)['contents']==row['contents']
    measures={};outputs=[]
    for (key,a),panel in table.items():
        assert sorted(panel)==list(range(140))
        data=[panel[i] for i in range(140)]
        dgn=measure([v['gold'] for v in gold],[x['prediction'] for x in data])
        assert dgn==prev['original' if a in 'RIF' else 'harness']
        for x in data:
            c=prefix[x['idx']]['cards'][x['cards']]
            x.update(audit(x['contents'],c,x['q']))
            outputs.append(x)
        score=dict(n=len(data),macro=dgn['macro'],correct=dgn['correct'],
           **{v:sum(int(x[v]) for x in data) for v in ('empty','ended','size','n_chars','asked','one_q','mastery','bracket','history_ref','self_ref','uncited')})
        measures[key+'@'+a]=score
        print(key,a,score)
    lines(out/'samples.jsonl',outputs)
    write(out/'scores.json',measures)
    write(out/'info.json',dict(n=len(outputs),deploy=deploy,proof=proof,weights=weights,distinct=len(raw),api=0,steps=0,
                           diagnosis=prev,scope='诊断单项离线复核。正文只记录表面行为，未打官方分数。'))
