"""Intersect this build with the 420 already frozen public cards; never inspect teacher notes."""
from build import P,rows,save,sha,writecsv,Path,sys,json,shutil
from collections import Counter
if __name__=='__main__':
    p=Path(sys.argv[1])/'teacher_only';out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__),out/'compare.py')
    src=P/'router_content_opd_20261212_r2/packet/train.jsonl'
    S={x['sample_id']:x for x in rows(p/'train420.jsonl')}
    E={(x['row'],x['old']):x for x in rows(p/'evidence.jsonl')}
    R={(x['old'],x['current']):x for x in rows(p/'pairs.jsonl')}
    result=[];seen=set()
    for x in rows(src):
        if x['id'] not in S:continue
        s=S[x['id']];i=s['row'];b=s['current'];a=s['positive']
        assert i not in seen
        seen.add(i)
        u=x['public'][1]['content']
        assert u.startswith('当前题\n['+b+']') and ('时间: '+s['cutoff']+'\n') in u
        hist=json.loads(u.split('学情记录\n')[1].split('\n预测诊断')[0])['可引用历史']
        clean=[]
        for txt in hist:
            q=txt.split(']')[0][1:]
            if q==b or not txt.endswith('正确'):continue
            assert txt.rsplit('时间: ',1)[1].splitlines()[0]<s['cutoff']
            clean.append(q)
        assert len(clean)<=2
        def check(q):return R[q,b]['mode']=='逐对撰写'
        for q in a:assert all(v['correct'] for v in E[i,q]['evidence'])
        extra=[q for q in a if q not in clean]
        result.append([i,b,'、'.join(clean),'、'.join(a),'、'.join(extra),'、'.join(q for q in extra if check(q)),
          '未匹配' if not a else '原卡无交集' if set(a).isdisjoint(clean) else '有交集'])
    assert seen==set(range(1,421))
    writecsv(out/'原卡与结构候选对照.csv',['训练行','当前题','原卡答对异题','结构关联且答对','原卡未显示的候选','其中逐对撰写','交集情况'],sorted(result))
    stats=dict(input=str(src),sha256=sha(src),n=len(result),coverage=Counter(x[-1] for x in result),extra_any=sum(bool(x[4]) for x in result),extra_written=sum(bool(x[5]) for x in result),review='visibility only, no new predictions or scores')
    save(out/'verified.json',stats);print(stats)
