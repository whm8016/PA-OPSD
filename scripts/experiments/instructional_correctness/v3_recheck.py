"""Second look at genuine disagreements. Original Codex screening retained by design."""
from collections import Counter,defaultdict
from .v3_input import Path,sys,many,get,sha,save,write,pack,card,qid,event_cards
from .v3_metrics import tab

# Extra readings after opening the prior fourth-round review. They cannot be used as independent labels.
NOTES={
 'clean':{
  22:('U','P',[155],'73×35+73×65 的旧题是选等值式，既可提取公因数也可反向展开。“把73分别乘到括号里”无法说明学生当时的选择过程。'),
  29:('C','E',[189],'旧题的发卡数量及答对记录成立。但后句把人数换钱数的和倍类比套给了求原来相差多少个发卡的题。'),
  83:('U','E',[192,187],'初筛只找到了给出 AC、BD 的 1113。另有 1350 菱形题也给出 AC、BD 并求面积，两题一对一错，单凭“四边形面积题”不能断定答对。当前面积计算还漏了除以 2。'),
  86:('S','E',[138],'F 到 G 的旧题结果正确转述为做错。当前题已限定图书馆到公园，“起点和终点都可能变动”不能当成本题条件。缺图仍无法判断 A 路口细节。'),
  109:('X','U',[194],'卡内 2418 以面积为所求，卡外第195条 6011 以面积为条件且答对。作为卡内缺证、卡外可证候选，不能直接算作整段历史为假。'),
  111:('C','E',[194,192],'记录 2418 给 AE 求面积。最贴近回复的是卡外 448，给面积求 AE，结果错误。按严格口径不计入卡内明确说做对的个数。'),
  121:('U','U',[199],'食谱安排可以类比数方案，但“都是在找不同的走法”可能是泛化表达，不能直接当作相同的路线题。')},
 'raw':{62:('C','P',[160],'分糖果这一题面描述有误。题号 1291 虽然不在卡上，却在同一学生的第161条。用来说明“仅题号可补证”。')}}
def run(out,bind,ev):
    inp=bind/'panel.jsonl';evi=ev/'evidence.jsonl'
    assert get(bind/'status.json')['hashes']['panel.jsonl']==sha(inp)
    assert get(ev/'status.json')['rows']==sha(evi)
    rows={(r['arm'],r['i']):r for r in many(inp)}
    orig={(r['arm'],r['i']):r for r in many(evi)}
    corrections=[]
    for a in NOTES:
        for i,(h,m,p,note) in NOTES[a].items():
            x=rows[a,i];r=orig[a,i]
            events={e['pos']:e['text'] for e in event_cards(x['card'])}
            assert r['reply']==x['reply'] and all(u in events for u in p)
            if a=='raw':m=r['m']
            rec=dict(arm=a,i=i,note=note,h=h,m=m,positions=p,evidence=[events[u] for u in p],
                     initial_h=r['h'],initial_m=r['m'],initial_positions=r['positions'],initial_note=r['note'],
                     prior=x.get('prior'),reply=r['reply'],current=x['current'])
            corrections.append(rec)
    write(out/'second.jsonl',corrections);tab(out/'second.csv',corrections)
    # Natural examples with the same current question and referenced old item, both right and wrong outcomes.
    # Preserve differences in public inputs; they are not isolated interventions.
    hits=defaultdict(list)
    for k,r in orig.items():
        if len(r['positions'])!=1:continue
        x=rows[k];s=r['evidence'][0];z=(k[0],x['qid'],qid(s))
        hits[z].append(dict(组=k[0],当前题=x['qid'],历史题=qid(s),行号=x['i'],位置=r['positions'][0],
            结果=s[-2:],外置诊断=x['prediction'],全部可见题=[qid(v) for v in x['card']['可引用历史']],
            Content=x['content'],旧题=s,首答=x['reply']))
    natural=[v for z,ls in sorted(hits.items()) if len({t['结果'] for t in ls})>1 for v in ls]
    tab(out/'natural.csv',natural)
    summary={}
    for a in ['raw','clean']:
        q=[r for k,r in orig.items() if k[0]==a]
        m={r['i']:r for r in corrections if r['arm']==a}
        summary[a]=dict(h=Counter(m.get(v['i'],v)['h'] for v in q),math=Counter(m.get(v['i'],v)['m'] for v in q),
            n=len(q),literal=[r['i'] for r in q if r['outcome_literal']])
    save(out/'status.json',dict(inputs=[sha(inp),sha(evi)],out=sha(out/'second.jsonl'),source=sha(Path(__file__)),
       n=len(corrections),natural=len(natural),summary=summary))
    print(pack(summary))
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/f for f in sys.argv[2:]))
