"""Trace every old and new span, and test the exact training and deployment interfaces."""
from . import *
from .local import flags
from .arbiter import ARMS
from .anchors import normalize
from .editor import edits
from .guard import validate
from ..tutor_harness20.design import tokenizer
from statistics import mean,median
from collections import Counter
import re,difflib

def rebuild(initial,diffs):
    out=''
    start=0
    for v in diffs:
        a,b=v['start'],v['end']
        assert start<=a<=b and initial[a:b]==v['old']
        out+=initial[start:a]+v['new']
        start=b
    return out+initial[start:]

def sentences(text):
    p=0
    for m in re.finditer(r'[。！？!?]+[”’）]*|\n+|$',text):
        if p<m.end():
            piece=text[p:m.end()]
            if piece.strip():yield dict(start=p,end=m.end(),text=piece)
            p=m.end()

def last_question(text):
    return next((t['text'].strip() for t in reversed(list(sentences(text))) if re.search('[？?]',t['text'])),'')
def retention(x,y):
    a,b=normalize(x)[0],normalize(y)[0]
    assert a and b
    seq=difflib.SequenceMatcher(None,a,b,autojunk=False)
    o,u=last_question(x),last_question(y)
    qold,qnew=normalize(o)[0],normalize(u)[0]
    whole=[normalize(s['text'])[0] for s in sentences(x) if len(normalize(s['text'])[0])>=6]
    same=[item for item in whole if item in b]
    return dict(length_old=len(a),length_new=len(b),keep=sum(s.size for s in seq.get_matching_blocks()),
           old_last=o,new_last=u,question='same' if qold and qold==qnew else
                    'changed' if qold and qnew else 'removed' if qold else 'added' if qnew else 'none',
           any_question_preserved=bool(qold and qold in b),
           same_sentences=len(same),total_sentences=len(whole),old_last_in_new=bool(qold and qold in b))

def trace_sentences(x,k,detail,alarms):
    """Sentence index for readback, not a new automatic judgement.
    A blank hit means no highlighted problem, not a claim that every premise was proven."""
    w=[]
    for line in sentences(x):
        start,end=line['start'],line['end']
        hit=flags(''.join(s['tag'] for s in alarms if s['chars'][0]<end and s['chars'][1]>start))
        refs=[]
        if k in ('R3','T3'):
            refs=['current:'+detail['q']]
            ev=detail['ce_proof'] if k=='R3' else [detail['proof']] if detail['proof'] else []
            if k=='T3':
                if line['text'].startswith(('学情依据','两题联系')):refs+=['prior:'+z['old'] for z in ev]
            elif ev:
                if start<125 or re.search('之前|那道|那题|两题|上次|以前|旧题|上回',line['text']):
                    refs+=['prior:'+z['old'] for z in ev]
        w.append(dict(line,tags=hit,context=refs))
    return w

def payload(t,z,src):
    assert t['id']==src['id'] and t['R0']==src['content'] and section(src)==t['T0']
    assert t['public_sha']==digest(src['public'])
    out=dict(src,content=z['R3'],teacher=make_tea(src,z['T3']))
    assert all(src[k]==out[k] for k in set(src)-{'content','teacher'})
    assert set(out)=={'id','public','prediction','teacher','content'}
    assert section(out)==z['T3'] and z['R3'] not in section(out)
    assert header(out)==t['header'] and card(out)==t['card']
    assert t['strategy']==src['public'][-1]['content'].split('教学策略：')[1].splitlines()[0]
    assert t['strategy']==out['public'][-1]['content'].split('教学策略：')[1].splitlines()[0]
    pub=encode(out['public']);tema=encode(out['teacher'])
    encoded=tokenizer().encode(out['content'],add_special_tokens=False)
    target=encoded.ids+[151645]
    assert pub==encode(src['public']) and target==ids(z['R3'])+[151645]
    assert target.count(151645)==1 and len(target)>10 and 151644 not in target
    assert len(pub)+max(192,len(target))<=32768 and len(tema)+192<=32768
    assert not any(m in str(out) for m in ('【独立短句】','独立验算，仅供核对','单独验算。','这次历史记录的作答结果是','那次你先把已知条件圈了出来','这次可以先把已知条件圈出来','教学示范中可参考的片段（仅供备课）'))
    assert DELIM not in out['public'][-1]['content'] and out['content'] not in str(out['public'])
    assert not set('HPSMVAI') & set(z.get('risk',''))
    trace=dict(i=t['i'],source=t['source'],q=t['q'],public=digest(pub),old_teacher=digest(encode(src['teacher'])),
           new_teacher=digest(tema),new_ce=digest(target),ce_text=digest(z['R3']),teacher_text=digest(z['T3']),
           ce_len=len(target),public_len=len(pub),teacher_len=len(tema),teacher_len_before=len(encode(src['teacher'])),
           ce_label_logit_range=[len(pub)-1,len(pub)-1+len(target)],
           student_generation_first_logit=len(pub)-1,teacher_generation_first_logit=len(tema)-1,
           new_gradients_measured=False,new_updates=0,unchanged_public=True,untruncated=True,
           source_changed=sorted(k for k in out if out[k]!=src[k]))
    return out,trace

def row_records(candidate,post,desk,inputs,markers):
    assets={m['q']:m for m in rows(R/'math01/results.jsonl')}
    trace=rows(R/'replay01/trace.jsonl')
    pack=[];checks=[];shown=[];details=[];sentence_map=[]
    assert len(candidate)==len(post)==len(inputs)==len(markers)==128
    for t,z,cur,u,obj,spans,grad in zip(cases(),candidate,post,inputs,rows(FIT),markers,trace,strict=True):
        i=t['i']
        assert i==z['i']==cur['i']==u['i']==spans['i']==grad['i']
        assert rebuild(t['R0'],z['from_R0'])==z['R3']
        assert rebuild(t['T2'],z['teacher_diff'])==z['T3']
        assert rebuild(u['R2'],z['ce_diff'])==z['checked_R2']
        assert rebuild(z['checked_R2'],z['through_repair'])==z['R3']
        assert t['T0']==u['T0'] and t['R0']==u['R0'] and t['R1']==u['R1'] and t['T2']==u['T2']
        tagset={k:cur[k] for k in ARMS}
        assert all(not set('HPSMVAI')&set(cur[k]) and 'N'in cur[k] for k in ('R3','T3'))
        audit=validate(t,z)
        p,q=payload(t,dict(z,risk=cur['R3']+cur['T3']),obj)
        assert q['public']==grad['public_hash'] and q['old_teacher']==grad['teacher_hash']
        pack.append(p);checks.append(q)
        text={k:z[k] if k in ('R3','T3') else u[k] for k in ARMS}
        sizes={k:len(ids(x)) for k,x in text.items()}
        assert sizes['R0']+1==grad['gold'] and sizes['R3']+1==q['ce_len']
        o=desk[i]
        row=dict(i=i,q=t['q'],topic=t['topic'],source=t['source'],picture=t['picture'],strategy=t['strategy'],
                body=text,tags=tagset,length=sizes,prior=cur['prior'],manual_initial={k:o[k] for k in ARMS},
                header=t['header'],card=t['card'],proposed=z['proof']['old'] if z['proof'] else None,
                cited=[h['old'] for h in z['ce_proof']],notes=[o['old'],o['R2_note'],o['T2_note'],o['edit_review']],
                edits=z['patch'],transfer=o['transfer'],method=z['method'],skip=z['skip_reason'],proof=assets[t['q']],
                samples=spans,local_guard=audit,teacher_edited=t['T2']!=z['T3'],body_changed=z['body_changed'],
                reserved_from_old={k:retention(t['R0'],text[k]) for k in ('R1','R2','R3')},
                teacher_delta=retention(t['T0'],z['T3']))
        shown.append(row)
        details.append(dict(i=i,source=t['source'],ce=z['from_R0'],teacher=edits(t['T0'],z['T3']),
                replacement=z['patch'],math=assets[t['q']],ce_proof=z['ce_proof'],teacher_proof=z['proof'],
                reason_if_omitted=z['skip_reason'],original_ce=digest(t['R0']),original_teacher=digest(t['T0']),
                final_ce=digest(z['R3']),final_teacher=digest(z['T3'])))
        sentence_map.append(dict(i=i,**{k:trace_sentences(text[k],k,z,spans.get(k,[])) for k in ['R0','T0','R3','T3']}))
    return pack,checks,shown,details,sentence_map

def value_stats(v):
    return dict(n=len(v),mean=round(mean(v),2),median=median(v),min=min(v),max=max(v),total=sum(v),over192=sum(t>192 for t in v))

def quality(items):
    def retention_stats(rows):
        return dict(n=len(rows),char_percent=round(100*sum(v['keep'] for v in rows)/sum(v['length_old'] for v in rows),2),
                 same_sentences=sum(v['same_sentences'] for v in rows),total_sentences=sum(v['total_sentences'] for v in rows),
                 one_or_more=sum(v['same_sentences']>0 for v in rows),
                 last=dict(Counter(v['question'] for v in rows)),anywhere=sum(v['old_last_in_new'] for v in rows))
    q={k:value_stats([r['length'][k] for r in items]) for k in ARMS}
    a={k:retention_stats([s['reserved_from_old'][k] for s in items]) for k in ('R1','R2','R3')}
    a['T3']=retention_stats([s['teacher_delta'] for s in items])
    return dict(length=q,retention=a,style=dict(Counter(t['method'] for t in items)),
        transfer=dict(Counter(t['transfer'] for t in items)),states=dict(Counter(t['strategy'] for t in items)),
        two_priors=[r['i'] for r in items if len(r['cited'])>1],link_count=sum(bool(r['cited']) for r in items),
        no_link=[r['i'] for r in items if not r['cited']],ce_source_proofs=sum(len(r['cited']) for r in items),
        planned_replacements=sum(r['body_changed'] for r in items),teacher_changes=sum(r['teacher_edited'] for r in items),
        source_unchanged={k:sum(v['method']=='unchanged' and v['source']==k for v in items)for k in ('DK','expert')},
        strategy_unchanged=128,raw_R2_retained=sum(t['body']['R2']==t['body']['R3'] for t in items))
