"""Summarize public, blinded checks separately from official Content and external Diagnosis."""
from .common import *
from .score import paired
from .facts import KEYS
from collections import defaultdict
def run(out,readout,*cases):
    cfg=read(use(readout,'info.json'))
    obj=rows(use(readout,'samples.jsonl'));lookup={(x['model']+'@'+x['field'],x['idx']):x for x in obj}
    assert len(obj)==len(lookup)
    tagged={}
    for stage in cases:
        masked=read(use(stage,'info.json'))
        assert read(use(masked['source'],'info.json'))['deploy']==cfg['deploy']
        signs=rows(use(masked['mask'],'previous.jsonl'))
        entries=rows(use(stage,'samples.jsonl'))
        review={int(r['code']):(r['tag'],r['why']) for r in entries}
        assert all(review[z['code']]==(z['tag'],z['why']) for z in signs)
        for z in entries:
            k=z['label'],z['idx'];x=lookup[k]
            assert not x['image'] and z['text']==x['contents'] and z['q']==x['q'] and z['ended']==x['ended']
            key=x['q'],x['contents']
            assert tagged.setdefault(key,(z['tag'],z['why']))==(z['tag'],z['why'])
    from .facts import features
    table=defaultdict(dict);combined=[];by=defaultdict(list)
    for (key,i),x in lookup.items():
        record=dict(x,variant=key,tag=None,why='',k='empty',finished=None,error=None)
        loc=x['q'],x['contents']
        if not x['image'] and loc in tagged:
            t,w=tagged[loc]
            record.update(tag=t,why=w,**features(record,t))
        combined.append(record)
        by[key].append(record)
        if record['tag'] is not None:table[key][i]=record
    lines(out/'samples.jsonl',combined)
    subsets={'text':lambda x:True,'not_in_420_visible':lambda x:not x['old_overlap'],
            'overlap_420':lambda x:x['old_overlap'],'lane1_structure':lambda x:x['coded'],
            'outside_lane1':lambda x:not x['coded']}
    totals={};diffs={};pairs=[]
    complete=sorted(k for k,v in table.items() if len(v)==86)
    assert complete
    for k in complete:
        data=table[k]
        assert len(by[k])==140 and len(data)==86 and sum(r['image'] for r in by[k])==54
        totals[k]={}
        for title,include in subsets.items():
            rows0=[r for r in data.values() if include(r)]
            cnt={h:sum(v[h] for v in rows0) for h in KEYS}
            cnt.update(n=len(rows0),q=len({r['q'] for r in rows0}))
            totals[k][title]=cnt
        print(k,{m:totals[k]['text'][m] for m in ('finished','ok','error','answer','uncertain','capped','empty')},totals[k]['not_in_420_visible']['finished'])
    for a in complete:
        for b in complete:
            if a==b:continue
            model,field=a.split('@');ref,other=b.split('@')
            if field!=other and model!=ref:continue
            if model==ref and field+other not in ['JT','JD','IR','FI','HF','JH','AB']:continue
            if model!=ref and not (model.startswith(('live','lesson','ce','fixed','continue','neutral','origin','nlive','nfixed')) and (ref=='base' or (ref=='origin' and model!='origin') or model.split('_')[-1]==ref.split('_')[-1])):continue
            if model!=ref and ref not in ('origin','base') and model.split('_')[0]+'-'+ref.split('_')[0] not in (
               'live-fixed','live-ce','fixed-ce','lesson-continue','lesson-neutral','lesson-live','continue-live','neutral-live','neutral-continue','lesson-ce','lesson-fixed','fixed-nfixed','live-nlive','nlive-nfixed'):continue
            left=table[a];right=table[b]
            diff=[]
            for i,x in sorted(left.items()):
                y=right[i]
                assert x['id']==y['id'] and x['q']==y['q']
                if model!=ref:
                    assert x['input_hash']==y['input_hash'] and x['prediction']==y['prediction']
                if model==ref and x['input_hash']==y['input_hash']:assert x['contents']==y['contents']
                d=dict(test=a,control=b,idx=i,u=x['u'],q=x['q'],cluster=x['cluster'],changed=x['contents']!=y['contents'],
                       old_overlap=x['old_overlap'],coded=x['coded'],changed_prompt=x['input_hash']!=y['input_hash'],
                       test_tag=x['tag'],control_tag=y['tag'],test_text=x['contents'],control_text=y['contents'],
                       **{m:x[m]-y[m] for m in KEYS})
                diff.append(d)
            pairs+=diff
            slices=dict(subsets)
            if field!=other:slices['input_changed']=lambda x:x['changed_prompt']
            summaries={}
            for title,include in slices.items():
                data=[x for x in diff if include(x)]
                if not data:continue
                stats=paired(data,('finished','ok','error','answer','uncertain','capped','empty'))
                stats.update(gain={f:sum(x[f]>0 for x in data) for f in KEYS},loss={f:sum(x[f]<0 for x in data) for f in KEYS},
                    same_text=sum(not x['changed'] for x in data),same_input=sum(not x['changed_prompt'] for x in data))
                summaries[title]=stats
            diffs[a+'-'+b]=summaries
    lines(out/'pairs.jsonl',pairs)
    write(out/'counts.json',dict(totals=totals,diffs=diffs))
    write(out/'info.json',dict(readout=readout,reviews=cases,n=len(combined),unique=len(tagged),complete=complete,
        masks={k:len(v) for k,v in table.items()},api=0,updates=0))
