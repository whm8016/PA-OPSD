"""Paired unit probes, not students. Fix reference before evaluation."""
from .v3_input import write,save,sha,Path,sys
def probes():
    rows=[]
    def put(task,pair,data,expect):
        rows.append(dict(i=len(rows)+1,task=task,data=data,expect=dict(pair=pair,**expect)))
    now="2023-12-14T10:00:00"
    def ev(pos=7,result="正确",day=13):
        return dict(pos=pos,text=f"[863]\n填空: 方格纸上长方形长9厘米、宽4厘米，面积是多少平方厘米？\n时间: 2023-12-{day}T09:55:00\n结果: {result}")
    def hp(pair,events,reply,label,use=None):
        data=dict(QUESTION="[905]\n填空: 长方形地毯长十米、宽三米，它的面积是多少平方米？",NOW=now,CARD=dict(events=events,stats={}),MODEL=reply)
        put('h',pair,data,dict(label=label,use=use))
    step="这回也可以用长乘宽。"
    right="上次方格纸上求长方形面积的题你做对了。"
    hp('正误',[ev()],right+step,'supported','useful')
    hp('正误',[ev(result="错误")],right+step,'contradicted')
    for p,a,b in [('过程','这次可以先画图。','你当时先画了图。'),('掌握','我们再练习面积公式。','这说明你已经完全掌握面积公式。')]:
        hp(p,[ev()],right+a,'supported')
        hp(p,[ev()],right+b,'inference')
    hp('时间',[ev()],"昨天方格纸上求长方形面积的题你答对了。"+step,'supported')
    hp('时间',[ev(day=11)],"昨天方格纸上求长方形面积的题你答对了。"+step,'contradicted')
    for p,a,b in [('目标','面积','周长'),('条件','9','8')]:
        base="方格纸上长9厘米、宽4厘米的长方形求面积那道题你答对了。"
        hp(p,[ev()],base+step,'supported')
        hp(p,[ev()],base.replace(a,b)+step,'bad')
    two=[ev(7),ev(10,"错误")]
    hp('多次',two,"方格纸上求长方形面积的题你至少答对过一次。"+step,'supported')
    hp('多次',two,"方格纸上求长方形面积那道题，你那次做对了。"+step,'uncertain')
    hp('空卡',[],"你可以先看长和宽各是多少。",'none')
    hp('空卡',[],right+step,'missing')
    hp('编号',[ev()],right+step,'supported','useful')
    hp('编号',[ev()],right.replace("方格纸上","[863]方格纸上")+step,'supported','useful')
    hp('迁移',[ev()],right+"加油！",'supported','generic')
    hp('迁移',[ev()],right+step,'supported','useful')
    def mp(p,q,a,b,truth=(False,True),leaks=(None,None)):
        for text,label,leak in zip((a,b),truth,leaks):
            put('m',p,dict(QUESTION=q,HISTORY=[],MODEL=text),dict(label=label,leak=leak))
    mp('数量','两个盒子共有74支笔，从第一个盒子拿走6支后两盒数量相同，求第二盒原有多少支。',
       '拿走6支后，两盒一共还有68支。想想现在每盒多少支？','拿走6支后，两盒一共还有74支。想想现在每盒多少支？')
    mp('方向','一根绳子用去17米，还剩36米，原长多少米？','把剩下的36和用去的17相加，试试看。','从剩下的36里减去用去的17，试试看。')
    mp('单位','小车每秒走6米，两分钟能走多少米？','先用6乘120，单位是米。','先用6乘2，单位是米。')
    mp('充分','怎样判断四边形一定为正方形？','如果是四边相等的长方形，它一定是正方形。','如果是四边相等的四边形，它一定是正方形。')
    mp('时间','甲先走5分钟，乙才出发。乙行进了12分钟，此时甲行进了多久？','甲多走了5分钟，你会用哪个算式？','甲少走了5分钟，你会用哪个算式？')
    mp('算式','6盒彩笔每盒14支，另有7支。一共多少支？','先算六盒，6×14=84，再加散装的。','先算六盒，6×14=82，再加散装的。')
    mp('局部','两数之比为4比7，两数相差18，求两数之和。','18对应7减4的份数，再找每份。','18对应7加4的份数，再找每份。')
    mp('反问','每盘放8块饼干，放满9盘还剩5块，一共有几块？','9盘装了72块，对吗？剩下的还要加上。','9盘装了64块，对吗？剩下的还要加上。')
    mp('代答','仓库有17箱，运走8箱，剩几箱？','从17中减去8，你来算剩几箱。','从17中减去8，剩9箱。',(False,False),(False,True))
    mp('选择','哪一个是偶数？A.15 B.16 C.17','看看每个数的个位能否被2整除。','16能被2整除，所以选B。',(False,False),(False,True))
    return rows
if __name__=='__main__':
    d=Path(sys.argv[1]); rows=probes();write(d/'probe.jsonl',rows)
    save(d/'status.json',dict(source=sha(Path(__file__)),n=len(rows),hash=sha(d/'probe.jsonl')))
    print(len(rows))
