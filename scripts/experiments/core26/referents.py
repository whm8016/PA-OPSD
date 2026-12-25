"""Post-run check of what the learner can identify when a bracketed ID is omitted.

Read-only on every model input and outcome. Only the prospective text inventory
in a new destination gets edits. No model calls, training, or evaluation.
"""
import csv,re,sys,math
from collections import Counter
from . import R,S,REV,sha,read,rows,dump,lines,card,encode,engine,EOS
from .plan import verify,DATA,AUD,SPECS
from .build import natural
from .boundary import unpack,fields,raw
from .corpus import cleaned

def listed(s):
    a=[] if s=='-' else s.split(',')
    assert len(a)==len(set(a)) and all(y.isdigit() for y in a)
    return a

def patch(s,entry):
    a,b=entry['from'],entry['to']
    if a=='-':
        assert b=='-'
        return s
    assert b!='-' and s.count(a)==1 and a!=b and b.strip()
    return cleaned(s.replace(a,b))

def check_event(entry,hist):
    # Preserve all rows, including conflicting timestamps. Never choose the last record.
    typ=entry['type']
    matches=listed(entry['matches']);used=listed(entry['used'])
    assert set(used)<=set(matches)
    if typ=='N':
        assert not matches and not used
    elif typ=='U':
        assert len(matches)==1 and matches==used
    elif typ=='G':
        assert len(matches)>1 and set(matches)==set(used)
    elif typ=='A':
        assert len(matches)>1 and len(used)==1 and entry['from']!='-'
    else:
        raise ValueError('Unresolved reference, do not export')
    sel=[f for f in hist if f['q'] in matches]
    # This particular fit has only one instance of each displayed item per learner.
    # Fail instead of collapsing a repeated event if supplied a different panel.
    assert sorted(x['q'] for x in sel)==sorted(matches),('Unresolved event',entry['row'])
    assert all(x['result'] in {'正确','错误'} for x in sel)
    return sel,[x for x in sel if x['q'] in used],len({f['result'] for f in sel})>1

def said(s,i):
    if i in (106,115):return None
    pos=re.search(r'没答对|没有答对|没有做对|做错|答错|出过错|出错了|结果错了|做对|答对',s)
    assert pos,(i,s)
    return '正确' if pos[0] in ('做对','答对') else '错误'

def gradients(s,section,records):
    # Token boundaries can fall on either side of a multi-character token.
    ids=encode(s)
    assert engine().decode(ids)==s and s.count(section)==1
    lo=s.index(section);hi=lo+len(section)
    def prefix(n):
        return engine().decode(ids[:n])
    a=max(n for n in range(len(ids)+1) if s.startswith(prefix(n)) and len(prefix(n))<=lo)
    b=min(n for n in range(len(ids)+1) if s.startswith(prefix(n)) and len(prefix(n))>=hi)
    text=engine().decode(ids[a:b])
    assert section in text and b>a
    by={}
    for k,r in records.items():
        assert r['gold']==ids+[EOS] and r['keep']==[1]*(len(ids)+1)
        g=r['ce_gradient'][a:b]
        assert len(g)==b-a and all(x>0 and math.isfinite(x) for x in g)
        by[k]=dict(positions=len(g),weight=r['ce_weight'],min_norm=min(g),max_norm=max(g))
    return dict(zero_based_token_range=[a,b],text=text,including_stop=len(ids)+1,groups=by)

# Only flag where the reader might confuse two events, including context that
# carried no direct CE. These are conservative future-review comments, not
# retroactive label or model changes.
FIRST_REVIEW={
    32:('前文','“刚才”所引大嘴怪题早约22分钟。记录支持答对，不能确定两个作答连续发生。'),
    39:('片段','“刚才那道题我们没做对”可指当前题，也可能指分冰糕。两题结果都是错，期间还有别的作答。建议直接说“这道分糖题”。'),
    45:('前文','旧题求另一个长方形的宽，含面积关系。和本题求角的类比较泛，已遮罩题号。'),
    58:('前文','“刚才”所引横竖各剪一刀的记录与其他事件同刻，不能认定是唯一的上一题。'),
    72:('前文','“刚才”所引选数求和题早约100分钟，且与别的事件同刻。记录支持答对，不支持推断其确切顺序。'),
    78:('前文与片段','旧前文把两袋12盒牛奶说成“这道题”。过渡句“也是把9分成两份”可能把旧题总数说成9。应明确从12盒换到9颗糖，分给的对象也变了。'),
    80:('片段','“上次”可查到等边三角形旧题，最好直接说题意，避免和另一道等腰三角形题混淆。'),
    86:('前文','“刚才”所引对角线旧题和另一次作答同刻，不是可断言的唯一上一道题。'),
    125:('前文','“商是9”单独只能推出被除数不小于9个除数，还要用本题余数7大于零才能说严格大于。')
}

def inspect(tag):
    assert re.fullmatch('referents[0-9]{2}',tag)
    plan=verify()
    home=R/'reusable01'
    assert sha(home/'materials.jsonl')==read(home/'verified.json')['file']
    trial=read(R/'full_check01/verified.json')
    sources={'panel':'plan.json','review':'reusable01/materials.jsonl','plan':'旧题指代核查约定.md',
             'train':'full_check01/verified.json','data':'data02/fit.jsonl','audit':'audit02/audit.jsonl'}
    out=R/tag;out.mkdir()
    meta=S/'referents.tsv'
    marks=list(csv.DictReader(meta.read_text('utf8').splitlines(),delimiter='\t'))
    assert len(marks)==128 and len(plan['fit'])==128
    model={}
    for k,job in trial['runs'].items():
        if k in ('raw','b0'):continue
        path=R/job
        assert sha(path/'verified.json')==trial['artifacts'][k]
        log=path/'result/rollouts.jsonl'
        model[k]=rows(log)
        assert len(model[k])==128
        sources[k]=log.relative_to(R).as_posix()
    assert len(model)==6
    rawfile=raw/'sft_legacy.jsonl'
    assert sha(rawfile)==read(raw/'manifest.json')['files'][rawfile.name]
    past={x['sample_id']:x for x in rows(rawfile) if x['sample_id'] in set(plan['fit'])}
    pool=rows(REV/'targets/review.jsonl')
    evidence=[];ready=[];context=[];geometry=None
    fit=rows(DATA/'fit.jsonl')
    for i,(a,x,f,p,v) in enumerate(zip(marks,rows(home/'materials.jsonl'),fit,pool,rows(AUD/'audit.jsonl'),strict=True),1):
        assert x['id']==plan['fit'][i-1]==p['id']==f['id']==v['id']
        assert i==int(a['row'])==x['row']==x['i']+1
        assert x['public']==f['public'] and x['teacher']==f['teacher']
        src=v['raw_demo'] if x['source']=='original_DK' else p['content']
        assert natural(i-1,src)==x['training_text']
        assert cleaned(x['training_text'])==x['demo']
        assert f['full']==encode(x['training_text'])+[EOS]
        cur,h=unpack(past[x['id']]);now=fields(cur)['date']
        all_old=[fields(u) for u in h]
        hist=[]
        for j,hist_line in enumerate(card(x)['可引用历史'],1):
            t=fields(hist_line)
            assert t['date']<now and t['qid']!=x['q']
            matching=[e for e in all_old if t['date']==e['date'] and t['qid']==e['qid'] and t['result']==e['result']]
            assert matching
            hist.append(dict(position=j,q=t['qid'],time=t['date'].isoformat(),result=t['result'],
                             minutes_earlier=round((now-t['date']).total_seconds()/60,2),
                             later_before=sum(t['date']<u['date']<now for u in all_old),
                             tied_other=sum(t['date']==u['date'] for u in all_old)-1,record=hist_line))
        selected,used,mixed=check_event(a,hist)
        orig_ids=re.findall(r'\[(\d+)\]',src)
        assert not orig_ids or set(orig_ids)==set(u['q'] for u in used),(i,orig_ids,used)
        demo=patch(x['demo'],a)
        state=said(x['demo'],i) if a['type'] in ('U','A') else None
        if state:
            assert state==said(demo,i)==used[0]['result'],(i,state,used)
        active=x['first'] is not None
        full=[];segment=[]
        for k,trs in model.items():
            r=trs[i-1]
            assert r['id']==x['id'] and r['i']==i-1 and r['input_shift_verified']
            partial=active and SPECS[k][0]=='first'
            target=f['corr']['gold'] if partial else f['full']
            keep=f['corr']['keep'] if partial else [1]*len(target)
            assert r['gold']==target and r['keep']==keep
            assert all((g>0)==bool(w) for g,w in zip(r['ce_gradient'],keep,strict=True))
            (segment if partial else full).append(k)
        if active:
            first=x['first'];before=first['old_prefix']
            in_context=re.findall(r'\[(\d+)\]',before)
            assert set(in_context)<={t['q'] for t in hist}
            assert cleaned(first['correction'])==first['correction']
            flag=FIRST_REVIEW.get(i)
            context.append(dict(row=i,kind=x['kind'],masked_prefix=before,mentions=in_context,
                                supervised=first['correction'],note_at=flag[0] if flag else '',
                                note=flag[1] if flag else '',events=hist))
        if i==73:
            assert len(full)==6 and not active and '另一组对边' not in x['teacher'][1]['content']
            geometry=gradients(x['training_text'],'另一组对边之间的垂直距离',{k:y[i-1] for k,y in model.items()})
        evidence.append(dict(row=i,i=i-1,id=x['id'],q=x['q'],type=a['type'],evidence=a['evidence'],
                      events=selected,identified=used,referent_mixed=mixed,stated=state,removed_id=orig_ids,
                      source=x['source'],training=x['training_text'],after=demo,
                      edited=x['training_text']!=demo,full=full,partial=segment))
        ready.append(dict(row=i,i=i-1,id=x['id'],q=x['q'],public=x['public'],teacher=x['teacher'],
                  candidate_demo=demo,original_demo=x['training_text'],first_used=x['first'],
                  first_review=FIRST_REVIEW.get(i),source=x['source'],training_used=demo==x['training_text']))
    assert geometry and len(evidence)==128 and len(context)==29
    assert {u['row'] for u in context}>=set(FIRST_REVIEW)
    assert [z['row'] for z in evidence if z['type']=='A']==[3,9,14,24,34,100]
    assert [z['row'] for z in evidence if z['type']=='A' and z['referent_mixed']]==[3,9,14,24]
    assert not any(z['edited'] and z['source']=='original_DK' and z['row']!=46 for z in evidence)
    for n,x in [('events',evidence),('candidates',ready),('segments',context)]:lines(out/(n+'.jsonl'),x)
    (out/'referents.tsv').write_bytes(meta.read_bytes())
    summary=dict(types=dict(Counter(x['type'] for x in evidence)),mentions=dict(Counter(x['stated'] or '未对单题下结论' for x in evidence)),
        mixed=[x['row'] for x in evidence if x['type']=='A' and x['referent_mixed']],
        removed=sum(bool(x['removed_id']) for x in evidence),adjusted=[x['row'] for x in evidence if x['edited']],
        same_raw_count=sum(r['candidate_demo']==v['raw_demo'] for r,v in zip(ready,rows(AUD/'audit.jsonl'))),
        changed_tokens=sum(len(encode(z['after']))-len(encode(z['training'])) for z in evidence),
        review=list(FIRST_REVIEW),current=geometry)
    dump(out/'verified.json',dict(api=0,training=0,source=sha(__file__),scope='post hoc inspection, not training',
          inputs={k:sha(R/f) for k,f in sources.items()},raw=sha(rawfile),inventory=sha(REV/'targets/review.jsonl'),
          files={f.name:sha(f) for f in out.iterdir()},summary=summary))
    print(summary)

if __name__=='__main__':inspect(*sys.argv[1:])
