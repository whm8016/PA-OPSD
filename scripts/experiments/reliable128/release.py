"""Second-source checks for weak correctness labels. R3/T3 are the frozen blind comparison.
The only pack allowed to leave the review stage contains the later, strictly filtered copy.
"""
from . import *
from .prior_topics import verify as options
from .judge import blind,votes,controls
from .arbiter import A2,raw,RISK,notes,apply_reading
from .edition import payload,trace_sentences,rebuild
from .guard import date_check,result,screen,find_spans
from .editor import edits
from .count import has
from .appendix import render,tab
from collections import Counter
import sys

TAG='blind3'
def edit_specs():
    records={}
    for line in (SRC/'release_options.tsv').read_text('utf8').splitlines():
        j,q,orig,now,note=line.split(' ')
        i=int(j)
        assert i not in records
        records[i]=dict(i=i,old=q,orig=orig,now=now,why=note)
    assert set(records)=={37,74}
    return records

def change(t,z,spec):
    i=t['i'];q=spec['old']
    assert i==z['i']==spec['i']
    p=z['proof']
    assert p['old']==q and p['record']in t['history'] and result(p['record'])=='正确'
    assert len(z['ce_proof'])==1 and z['ce_proof'][0]['record']==p['record']
    date_check(spec['now'],p['record'],t['header'])
    assert z['R3'].startswith(spec['orig']) and z['R3'].count(spec['orig'])==1
    ce=spec['now']+z['R3'][len(spec['orig']):]
    old='学情依据：['+q+'] 当次正确。题意为'
    new='学情依据：['+q+'] 只比较两题的题意，不评价当时的表现。题意为'
    assert z['T3'].count(old)==1
    te=z['T3'].replace(old,new)
    if i==74:
        before='先找那些数字是“0”的行和列，把它们对应的格子都画上小叉叉，表示绝对不能放。'
        after='先看看有没有标“0”的行或列。如果有，就在对应格子里画上小叉，表示不能放帐篷。'
        assert before in ce
        ce=ce.replace(before,after)
    assert ce!=z['R3'] and te!=z['T3'] and te.replace(new,old)==z['T3']
    assert not screen(ce+te) and not find_spans(ce)
    assert all(k not in ce+te for k in ('答对','当次正确','答错','你会','已经掌握','表扬','当时是','你当时'))
    assert ce.endswith('？') and '两题联系：'in te and '可用的下一问：'in te
    return dict(i=i,R3=ce,T3=te,why=spec['why'],old=q,
        ce_diff=edits(z['R3'],ce),teacher_diff=edits(z['T3'],te),
        original_ce=digest(z['R3']),original_teacher=digest(z['T3']),source_record=digest(p['record']))

def inputs_for_changed():
    plans=edit_specs()
    bank={v['q']:v for v in rows(R/'math01/results.jsonl')}
    draft=R/'repair01/draft.jsonl'
    assert sha(draft)==read(draft.parent/'manifest.json')['draft']
    option=options()
    assert set(plans)=={q['i']for q in option['warnings']if q['used']}
    jobs=[];texts=[];labels=[];fixes=[]
    for t,v,prior in zip(cases(),rows(draft),rows(R/'blind2/texts.jsonl'),strict=True):
        i=t['i']
        assert i==v['i']==prior['i']
        if i not in plans:continue
        s=change(t,v,plans[i])
        fixes.append(s)
        z=dict(R0=t['R0'],T0=t['T0'],R3=s['R3'],T3=s['T3'])
        assert z['R0']==prior['R0'] and z['T0']==prior['T0'] and all(z[k]!=prior[k] for k in ('R3','T3'))
        q,m=blind(t,z,bank[t['q']],True)
        assert q['i']==m['i']==i and t['id']not in str(q)
        jobs.append(q);texts.append(dict(i=i,**z));labels.append(m)
    return dict(jobs=jobs,mapping=labels,texts=texts,changes=fixes)

def freeze_changes(write=False):
    d=R/TAG
    if write:d.mkdir()
    assert d.is_dir()
    rec=inputs_for_changed()
    m=dict(base=sha(R/'blind2/manifest.json'),rules=sha(SRC/'judge.py'),option=sha(R/'option01/manifest.json'),
           plan=sha(R/'旧题选项补查说明.md'),input=sha(R/'source01/cases.jsonl'),math=sha(R/'math01/results.jsonl'),
           calls=len(rec['jobs']),unchanged=128-len(rec['jobs']),reuse='by content equality, not a separate effect size')
    for k,v in rec.items():
        p=d/(('map'if k=='mapping'else k)+'.jsonl')
        if write:freeze(d,p.name,v)
        assert rows(p)==v
        m[k]=sha(p)
    if write:freeze(d,'manifest.json',m)
    assert read(d/'manifest.json')==m
    return m

def pending():
    votes3,fail=votes(TAG)
    for i,r in votes3.items():
        print(i,[(k,raw(r[k]),r[k]['issues'])for k in A2])
    print('valid',len(votes3),'failed',fail)

def supplement(drafts,records,meta):
    from . import clarify
    freeze_changes()
    clarify.freeze_changes()
    additions={};review={};opinions={};origin={}
    for tag in (TAG,clarify.TAG):
        mod={v['i']:v for v in rows(R/tag/'changes.jsonl')}
        new,fail=votes(tag)
        assert not fail and set(new)==set(mod) and set(new).isdisjoint(additions)
        extra=notes(int(tag[-1]))
        assert all(i in mod and k in A2 for i,k in extra)
        additions.update(mod); review.update(new);opinions.update(extra)
        origin.update({i:tag for i in mod})
    current={};texts=rows(R/'blind2/texts.jsonl')
    for t,z,x,m in zip(cases(),drafts,records,texts,strict=True):
        i=x['i']
        assert i==t['i']==z['i']==m['i']
        assert all(x['body'][k]==m[k] for k in A2)
        assert x['reviews'][1]['R3']['post']==x['tags']['R3'] and x['reviews'][1]['T3']['post']==x['tags']['T3']
        fixed=additions.get(i)
        if not fixed:
            ret=dict(i=i,modified=False,R=x['body']['R3'],T=x['body']['T3'],reason='',status='沿用已核对原文',
                old=x['proposed'],verified_step=True,weak_label=False,ballot='blind2',evidence=x['reviews'][1])
        else:
            v=review[i]
            assert rebuild(x['body']['R3'],fixed['ce_diff'])==fixed['R3']
            assert rebuild(x['body']['T3'],fixed['teacher_diff'])==fixed['T3']
            # Require explicit checks for both amended texts, even if the supplementary call found no risk.
            audit={}
            for k in A2:
                base=x['tags'][k];p=opinions.get((i,k))
                grade=raw(v[k]);risk=(set(grade)-set(base))&set(RISK)
                if 'N'in base and 'N'not in grade:risk.add('N')
                if k in ('R3','T3')or risk:assert p and risk<=set(p['seen']),(i,k,risk)
                final=apply_reading(base,p['action'])if p else base
                if k in ('R3','T3'):
                    assert 'L'in final and 'N'in final and not set(RISK)&set(final)
                else:assert final==base,(i,k,'new evidence in original requires separate review')
                audit[k]=dict(before=base,blind=grade,post=final,reason=p,issues=v[k]['issues'],
                               additional_review=''.join(sorted(risk)))
            weak=origin[i]==TAG
            message='仅沿用旧题本身，不使用其正误作个人评价' if weak else '按题意指明具体旧题，核对正误'
            ret=dict(i=i,modified=True,R=fixed['R3'],T=fixed['T3'],reason=fixed['why'],
                status=message,old=fixed['old'],verified_step=True,weak_label=weak,
                ballot=origin[i],evidence=audit,path=v['path'],sha=v['sha'],edits=fixed)
        for k in ('R3','T3'):
            label=ret['evidence'][k]['post']
            assert not set(label)&set(RISK)and 'N'in label
            assert ('L'in label)==bool(x['cited'])
        current[i]=ret
    assert len(current)==len(records)==len(meta)==128
    return current

def delivery(drafts,records,details,packs,checks,sentence_map):
    table=supplement(drafts,records,details)
    previous=[]
    for t,z,w,o,d in zip(cases(),drafts,records,rows(FIT),details,strict=True):
        i=w['i'];j=i-1;v=table[i]
        assert [t['i'],z['i'],d['i'],checks[j]['i']]==[i]*4
        if v['modified']:
            a,b=payload(t,dict(z,R3=v['R'],T3=v['T'],risk='LN'),o)
            assert a['public']==packs[j]['public'] and set(b['source_changed'])=={'teacher','content'}
            assert a['id']==o['id']and b['public']==checks[j]['public']
            d['frozen_ce']=d['final_ce'];d['frozen_teacher']=d['final_teacher']
            d['after_blind2']=v['edits']
            d.update(final_ce=digest(v['R']),final_teacher=digest(v['T']))
            w['release']=dict(R=v['R'],T=v['T'],reason=v['reason'],evidence=v['evidence'],weak=v['weak_label'])
            previous.append(checks[j]);checks[j]=b;packs[j]=a
            sentence_map[j].update(released_R=trace_sentences(v['R'],'R3',z,[]),released_T=trace_sentences(v['T'],'T3',z,[]))
        assert d['final_ce']==digest(packs[j]['content'])==digest(v['R'])
        assert d['final_teacher']==digest(section(packs[j]))==digest(v['T'])
        v.update(public=digest(o['public']),ce=d['final_ce'],note=d['final_teacher'],
                 ce_tokens=checks[j]['ce_len']-1,note_tokens=len(ids(v['T'])),teacher_tokens=checks[j]['teacher_len'])
    v=list(table.values())
    score=lambda k:{lab:sum(has(g['evidence'][k]['post'],lab) for g in v)for lab in ('P','H','S','M','V','A','I','N','L','STEP')}
    info=dict(n=len(v),additional=[q['i']for q in v if q['modified']],reused=sum(not q['modified'] for q in v),
              records_only=sum(bool(q['old'])and q['weak_label'] for q in v),
              by_ballot=dict(Counter(q['ballot']for q in v)),
              teachers_edited=[q['i'] for q in v if q['modified'] and q['edits']['teacher_diff']],
              avg_ce=round(sum(g['ce_tokens']for g in v)/len(v),2),avg_note=round(sum(g['note_tokens']for g in v)/len(v),2),
              over192=sum(g['ce_tokens']>192 for g in v),R=score('R3'),T=score('T3'),previous_token_views=previous)
    return v,info

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='freeze':print(freeze_changes(True)['calls'])
    elif sys.argv[1]=='pending':pending()
    else:raise ValueError('expected freeze or pending')
