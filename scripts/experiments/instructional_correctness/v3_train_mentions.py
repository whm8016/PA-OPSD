"""Evidence-linked audit of this frozen training set. Not an automatic labeler."""
from collections import Counter,defaultdict
from .v3_input import Path,sys,save,write,many,sha,qid,csv,re,pack,get
from .v3_metrics import tab
HASH='00c025ea73b85cd432af7279b223efd9798debe87afd50affa7d1fb494cfbf11'
# Manual reading of the non-literal positives. These decisions apply only to HASH.
NEUTRAL={80,155,159,160,254,258,347,368,388}
EXTRA={58,76,98,114,119,135,215,230,236,248,255,262,267,295,298,301,302,313,318,322,
       326,330,337,348,349,353,355,367,371,372,378,382,383,394,396,405,406,419}

def affirmed(s):
    # Frozen corpus lexemes only. In particular exclude 没做对 and 一定可以做对的.
    return [m for m in re.finditer(r'(?:答|做|选)对[了啦的过]',s)
             if not re.search('没|可以|肯定能|一定能|未$',s[max(0,m.start()-4):m.start()])]

def collect_rows(data,notes):
    checked={(int(t['i']),int(t['pos'])):t for t in notes}
    assert len(checked)==len(notes)==47 and len({i for i,p in checked})==45
    used=set();rows=[];seen=Counter()
    for t in data:
        i=t['i'];s=t['clean']
        hits=affirmed(s)
        if hits:assert any(v.endswith('正确')for v in t['references']),i
        assert len(t['shown'])==len(t['positions'])==len(set(t['positions']))
        for v in t['references']:
            positions=[p for p,e in zip(t['positions'],t['shown']) if e==v]
            assert positions and qid(v)>0
            if v.endswith('错误'):
                assert len(positions)==1
                p=positions[0];doc=checked[i,p]
                assert doc['quote']and doc['quote']in s and (i,p) not in used
                used.add((i,p));quote=doc['quote'];note=doc['note'];kind='未明说正误'
                if hits:assert i in {185,192,319}
            else:
                assert v.endswith('正确')
                if i in NEUTRAL:
                    kind='未明说正误';note='未评价旧题结果';quote=s[:92]
                    assert not hits
                elif i in EXTRA:
                    kind='表扬或成功';note='有正向评价，未使用做对、答对、选对'
                    m=re.search(r'棒|出色|做得很好|挑战成功',s)
                    assert m and not hits,i
                    quote=s[max(0,m.start()-60):m.end()+4]
                else:
                    assert hits,i
                    kind='明说对';note='按旧题评价词归类'
                    if i in {185,192,319}:note='只把肯定分配给这道有正确记录的旧题'
                    if i in {173,333}:note='两道均正确，“都”对应两道旧题'
                    if len(positions)>1:note+='。卡内相同文字及结果出现多次，只计一次引用'
                    m=hits[0];quote=s[max(0,m.start()-57):m.end()+38]
            assert quote.strip() and quote in s
            seen[i]+=1
            rows.append(dict(i=i,order=seen[i],positions=positions,qid=qid(v),actual=v[-2:],wording=kind,
                excerpt=quote,note=note,event=v,clean=s,old=t['old'],current=t['current']))
    assert used==set(checked)
    return rows
def run(out,src,review):
    path=src/'targets.jsonl';f=review/'training_wrong.tsv'
    assert sha(path)==HASH and get(src/'status.json')['n']==420
    items=many(path)
    assert [t['i']for t in items]==list(range(1,421))
    with f.open(encoding='utf8',newline='')as z:notes=list(csv.DictReader(z,delimiter='\t'))
    rows=collect_rows(items,notes)
    assert len(rows)==361 and len({t['i']for t in rows})==354
    by_result={v:Counter(t['wording'] for t in rows if t['actual']==v)for v in ['正确','错误']}
    same=defaultdict(list)
    for t in rows:same[t['qid']].append(t)
    both={q:l for q,l in same.items() if len({t['actual']for t in l})==2}
    def to_csv(t):
        return dict(训练行=t['i'],本行第几条引用=t['order'],对应卡内原位置=t['positions'],旧题号=t['qid'],旧题实际=t['actual'],
          示范表达=t['wording'],清洗稿片段=t['excerpt'],核对说明=t['note'],引用原文=t['event'],清洗稿=t['clean'],原稿=t['old'],当前题=t['current'])
    write(out/'details.jsonl',rows)
    for name,data in [('wrong', [t for t in rows if t['actual']=='错误']),('all',rows),('same_question',[t for q in sorted(both) for t in both[q]])]:
        tab(out/(name+'.csv'),[to_csv(t) for t in data])
    summary=dict(n=420,target_with_history=354,mentions=len(rows),classes=by_result,
       explicit_examples=len({t['i'] for t in rows if t['wording']=='明说对'}),
       distinct_identical=[t['i']for t in rows if len(t['positions'])>1],
       both_outcomes=len(both),same_case={str(q):{k:sorted(t['i'] for t in l if t['actual']==k) for k in ['正确','错误']}for q,l in both.items()},
       exclusions=dict(future=[347,361],current_negative=[324,341,366],also_old_positives=[341,366],
             double=[173,333],mixed=[185,192,319],choice=[329]),
       review='Codex. Descriptive categories for archived training references only.',paid=0,code=sha(Path(__file__)),
       inputs={str(v):sha(v) for v in [f,path]},files={v.name:sha(v)for v in out.iterdir() if v.suffix in ('.csv','.jsonl')})
    save(out/'status.json',summary)
    print(by_result,summary['explicit_examples'],summary['both_outcomes'],summary['same_case']['770'])
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/n for n in sys.argv[2:]))
