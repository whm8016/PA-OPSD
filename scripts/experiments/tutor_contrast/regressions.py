"""Auditable lower bound. Phrase checks locate human-reviewed evidence, not predictions."""
from .plan import OLD,PRE,rows,read,write,digest,add,split,facts,Path,sys
CASES={
110:(1,'一共还是32块',3,'32+4+4=40','内部转交总量不变。'),
242:(0,'从快到慢',1,'从大到小','单台机同时到达，短作业先做。'),
165:(2,'用总路程减去货车走的路程',3,'520 ÷ 4 = 130 千米','总路程除以时间给速度和。前一轮仅路程关系合格，先出发的说法也错。'),
259:(2,'剩下的就是蛋妹的2倍',3,'蛋妹 + 6 = 24','漏乘二。'),
263:(2,'剩下的就是蛋妹的2倍',3,'蛋妹 + 6 = 24','漏乘二，同259的题。'),
150:(1,'代入第二个等式',2,'49 × 19','商乘余数反推除数无依据。'),
126:(1,'再加2',3,'再减去2','逆运算方向错。'),
82:(0,'最少拿1颗',2,'(0,9)','每人至少一颗。'),
130:(0,'每人至少一颗',1,'(0,9)','每人至少一颗，同82的题。')}
def run(o):
    o.mkdir()
    d={t['i']:t for t in rows(OLD/'screen01/feedback.jsonl')}
    assert len(d)==34 and set(CASES)<=set(d)
    fs=[PRE.parent/'tutor_transfer_20261216_r1/phase03/result/live_train.jsonl']+[OLD/f'cycle0{j}/result/live_train.jsonl' for j in [1,2,3]]
    byid=[{r['id']:r for r in rows(f)} for f in fs]
    for i,t in d.items():
        x=[m[t['id']] for m in byid]
        assert all(r['prediction']==t['prediction'] and r['prompt']==t['prompt'] for r in x)
        texts=[r['content'] for r in x]
        if i in CASES:
            a,p,c,n,why=CASES[i]
            assert a<c and p in texts[a] and n in texts[c]
        add(o/'evidence.jsonl',dict(i=i,problem=split(t)[0].split('知识点')[0],q=facts(t)[0],texts=texts,witness=CASES.get(i)))
    ans=dict(n=len(d),distinct=len({facts(t)[0] for t in d.values()}),at_least=len(CASES),questions=len({facts(d[i])[0] for i in CASES}),hashes=[digest(f) for f in fs],file=digest(o/'evidence.jsonl'))
    write(o/'counts.json',ans)
    print({k:v for k,v in ans.items() if isinstance(v,int)})
if __name__=='__main__':run(Path(sys.argv[1]))
