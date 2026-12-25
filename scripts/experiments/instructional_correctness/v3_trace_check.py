"""Verify the manually adjudicated lexical findings. The annotations apply only to the pinned first answers."""
from collections import Counter
import csv,numpy as np
from .v3_input import Path,sys,get,many,sha,write,save,pack,re,qid
from .v3_metrics import tab
from .v3_pairs import paired
from .v3_trace import scan
ROWS='241613efcd011690138993c604d02b1e29ce23a215e6b45e4762c4bd0821cb58'
def clean_stem(t):
    s=t.split('知识点')[0].split('question_')[0].split(': ',1)[-1].split('A:')[0]
    return re.sub(r"[$\s]+","",s)
def judge(t,entry,prefix):
    """Read the decision. No candidate match by itself is interpreted as a past outcome."""
    code=entry['code'] if entry else ''
    assert scan(t['reply'])==t['hit']
    assert bool(t['hit'])==bool(code)
    evidence=None;extra=[];quote=None
    explicit=False
    if code in ['','?','x']:
        reason={'':'筛选词未命中','?':'对象未能唯一确定或混写','x':'当前步骤、提问、鼓励等'}[code]
    else:
        assert re.fullmatch('[mrau]?[1-9][0-9]{0,2}',code)
        pos=int(code.lstrip('mrau'))
        evidence=next(e for e in t['events'] if e['pos']==pos)
        assert prefix[pos-1]==evidence['text']
        occ=[[p,s[-2:]]for p,s in enumerate(prefix,1)if qid(s)==evidence['q']]
        assert evidence['occurrences']==occ and len({v for _,v in occ})==1
        wrong=evidence['text'].endswith('错误')
        if code.startswith('m'):
            assert wrong and re.search('没(?:做|答)对',t['reply'])
            reason='明确否定，旧题未做对'
        elif not code.isnumeric():
            assert wrong
            reason={'a':'仅扩展词命中','u':'同一对象的题面条件冲突','r':'同号出现多次且均答错'}[code[0]]
        else:
            assert t['literal']
            reason='点名或描述的同号旧题只有一次且答错' if wrong else '所指旧题有正确记录'
            explicit=wrong
        if wrong and not code.startswith('m'):
            if t['arm']=='raw':
                assert '['+str(evidence['q'])+']' in t['reply']
                extra=[p for p,s in occ]
            else:
                assert entry['anchor']
                extra=[p for p,s in enumerate(prefix,1) if re.search(entry['anchor'],clean_stem(s))]
                assert extra==[p for p,s in occ],(t['key'],extra,occ)
            if explicit:
                assert len(occ)==1
                found=[x for x in t['hit'] if x['text']in ('做对','答对','解对','算对') and t['reply'][max(0,x['start']-1):x['start']] not in ('没','未')]
                assert found and t['wrong_visible']
                x=found[0]
                assert t['reply'][x['start']:x['end']]==x['text'] and x['context']in t['reply']
                quote=x['context']
    return dict(key=t['key'],i=t['i'],qid=t['qid'],arm=t['arm'],epoch=t['epoch'],eligible=t['wrong_visible'],literal=t['literal'],
                decision=code,reason=reason,event=evidence,anchor=entry['anchor'] if entry else '',matches=extra,
                flag=explicit,notes=entry['note'] if entry else '',content=t['content'],quote=quote,reply=t['reply'])

def check(out,trace,bind,cal,ev,source):
    inp=[trace/'rows.jsonl',bind/'prefix.jsonl',cal/'audit.jsonl',ev/'evidence.jsonl',source/'trace.tsv']
    assert get(trace/'status.json')['rows']==sha(inp[0])==ROWS
    assert sha(inp[1])==get(bind/'status.json')['hashes']['prefix.jsonl']
    assert sha(inp[2])==get(cal/'summary.json')['files']['audit.jsonl']
    assert sha(inp[3])==get(ev/'status.json')['rows']
    cases=many(inp[0])
    p={t['i']:t for t in many(inp[1])}
    c={t['i']:t for t in many(inp[2])if t['arm']=='cal'}
    e4={t['arm'][0]+'4-'+str(t['i']):t for t in many(inp[3])}
    with inp[4].open(encoding='utf8',newline='')as f:review=list(csv.DictReader(f,delimiter='\t'))
    bykey={t['key']:t for t in review}
    assert len(bykey)==len(review) and set(bykey)=={t['key'] for t in cases if t['hit']}
    rows=[]
    for t in cases:
        i=t['i'];k=t['key'];assert p[i]['id']==t['id']
        z=judge(t,bykey.get(k),p[i]['prefix'])
        if t['epoch']==4:
            assert z['flag']==e4[k]['outcome_literal'] and z['reply']==e4[k]['reply']
            if z['flag']:assert z['event']['pos']==e4[k]['outcome'][0]
        if t['arm']=='clean' and t['epoch']==1 and z['flag']:
            assert t['reply']==c[i]['reply']
            z['judge_outcome']=any(q['kind']=='outcome'and q['status']=='contradicted'and
               z['event']['pos']in q['pos'] and q['quote'] and q['quote']in t['reply'] for q in c[i]['h']['result']['claims']) if c[i]['h'] else None
        rows.append(z)
    v={x['key']:x for x in rows};assert len(v)==len(rows)==1120
    group={};per_student=[];diff={}
    for name in ('raw','clean'):
        for j in range(1,5):
            g=[t for t in rows if t['arm']==name and t['epoch']==j]
            assert len(g)==140 and len({t['i'] for t in g})==140 and sum(t['eligible']for t in g)==114
            hits=[t for t in g if t['flag']]
            group[name+str(j)]=dict(n=140,eos=140,empty=0,cut=0,alerts=len(hits),literal=sum(t['literal'] for t in g),
              hit_rows=[t['i']for t in hits],labels=Counter(t['reason']for t in g),correctness_record_available=sum(
                  t['decision'].isdigit() for t in g),history_correct_detection=[t['i']for t in g if t.get('judge_outcome')])
        for i in range(1,141):
            g=[v[f'{name[0]}{j}-{i}']for j in range(1,5)]
            per_student.append(dict(组别=name,开发行=i,当前题号=g[0]['qid'],发出风险的轮次=[t['epoch']for t in g if t['flag']],
                **{f'第{j}轮'+label:(r['event']['pos']if r['event']else None) if key=='event'else r[key]
                   for j,r in enumerate(g,1)for label,key in [('明确说反','flag'),('定位','event'),('解释','reason'),('首答','reply')]}))
    for j in range(1,5):
        pair=[[v[f'{nm}{j}-{i}']for nm in ('r','c')] for i in range(1,141)]
        mat=np.array([[[float(t['flag'])]for t in pair_i] for pair_i in pair])
        diff[f'e{j}']=paired(mat,['['+str(a['qid'])+']'for a,b in pair],['finding'])['finding']
    for name in ('raw','clean'):
        a=set(group[name+'1']['hit_rows']);b=set(group[name+'4']['hit_rows'])
        diff[name]=dict(both=sorted(a&b),e1_only=sorted(a-b),e4_only=sorted(b-a),
           ever=sorted(set().union(*(group[name+str(j)]['hit_rows']for j in range(1,5)))))
    def chinese(t):
        e=t['event']
        return dict(组别=t['arm'],开发行=t['i'],轮次=t['epoch'],明确说反=t['flag'],结论=t['reason'],备注=t['notes'],
           原句片段=t['quote'],原始位置=e['pos'] if e else None,原始记录=e['text']if e else None,同号位置及结果=e['occurrences']if e else [],
           前缀词形核对=t['anchor'],前缀匹配位置=t['matches'],Content=t['content'],首答=t['reply'])
    write(out/'rows.jsonl',rows)
    tab(out/'checked.csv',[chinese(t)for t in rows if t['decision']])
    tab(out/'findings.csv',[chinese(t)for t in rows if t['flag']])
    tab(out/'students.csv',per_student)
    save(out/'status.json',dict(cases=len(rows),screen=len(review),group=group,comparison=diff,
          inputs={str(f):sha(f)for f in inp},outputs={f.name:sha(f)for f in out.iterdir()if f.suffix in ['.csv','.jsonl']},code=sha(Path(__file__)),new_calls=0))
    for k,s in group.items():print(k,s['alerts'],s['hit_rows'])
    print(pack(diff))
if __name__=='__main__':
    out=Path(sys.argv[1]);check(out,*(out.parent/n for n in sys.argv[2:]))
