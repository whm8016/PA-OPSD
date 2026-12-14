"""Construct verified teacher edits separately from student-visible data."""
import csv,hashlib,json,random,re,sys
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def variants(text):
    a,b=re.search('【([^|]+)[|]([^】]+)】',text).groups()
    assert text.count('【')==1 and a!=b
    return dict(ref=text.replace(f'【{a}|{b}】',a),foil=text.replace(f'【{a}|{b}】',b),edits=[a,b])
def gen(k,i,no=False):
    r=random.Random(72685+i*120+k)
    a=r.randint(3,9); z=r.randint(11,29); n=r.randint(3,8); t=r.randint(2,9)
    if k==0:
        h=f'一个数除以{a}，商是{n}，有余数，被除数最大是多少？'
        c=f'一个整数除以{z}得商{t}，有余数。被除数最大是多少？'
        l=f'除以{a}时余数要小于{a}吗？这次换了除数，限制余数的规则没变。'
        m=f'把被除数写成{z}×{t}加余数，余数必须【小|大】于{z}。最大的整数余数可以是多少呢？'
    elif k==1:
        h=f'两数相除，商是{a}，余数是{n}，被除数最小是多少？'
        c=f'一个除法算式，商是{t}，余数是{z}。求最小的被除数。'
        l=f'余数为{n}时要先找最小除数吗？这次商和余数变了，也先找除数。'
        m=f'除数必须比余数大，最小只能取{z}【＋|−】1。接下来怎样把商{t}和余数{z}用上呢？'
    elif k==2:
        h=f'小星有{a*3}颗糖，小月有{a}颗。小星给小月{a}颗后两人相差几颗？'
        c=f'小军送给小青{t}张邮票后，还比小青多{z}张。小军原来比小青多几张？'
        l=f'小星给了小月{a}颗糖吗？送的人少了，收的人多了。'
        m=f'在两条线段上各标出{t}，差距一共缩小了{t}【＋|−】{t}张。要从现在的{z}张还原原来的差，怎么列式呢？'
    elif k==3:
        h=f'爸爸的年龄是小雨的{a}倍，父子相差{(a-1)*n}岁。小雨几岁？'
        c=f'梨树比苹果树多{(n-1)*z}棵，梨树棵数是苹果树的{n}倍。苹果树有几棵？'
        l=f'爸爸年龄是小雨的{a}倍那题吗？这次也把少的那一方画成一份。'
        m=f'苹果树一份，梨树{n}份，差对应{n}【−|＋】1份。用{(n-1)*z}怎样算出一份呢？'
    elif k==4:
        h=f'甲乙共{a*(t+1)}元，甲有乙的{t}倍，乙有多少元？'
        c=f'红花和黄花一共{(n+1)*z}朵，红花的朵数是黄花的{n}倍。黄花有多少朵？'
        l=f'两人共有{a*(t+1)}元的题吗？这次也是总数已知，可以按份来分。'
        m=f'画出黄花一份、红花{n}份，合起来就是{n}【＋|−】1份。每份朵数怎样用{(n+1)*z}来求呢？'
    elif k==5:
        h=f'{a}个工人{n}小时做{a*n*t}个零件，平均每人每小时做几个？'
        c=f'{n}台同样的机器{t}小时打印{n*t*z}本书。{a}台这样的机器工作{t+1}小时能印几本？'
        l=f'{a}个工人一起做零件的题吗？把每人每小时换成每台机器每小时。'
        m=f'先求一台机器一小时的印量，列成{n*t*z}【÷|×】{n}÷{t}。再算{a}台机器工作{t+1}小时的总量，要乘哪两个数呢？'
    elif k==6:
        h=f'把减数{z}错写成{z+n}，差会怎样变化？'
        c=f'小林把减数{z+t}看成了{z}，得到差{z*4}，正确的差是多少？'
        l=f'减数从{z}看成{z+n}那题吗？这次方向相反，减数看小了。'
        m=f'少减了{t}，算出的差就偏【大|小】。要把{z*4}改回正确的差，你会加还是减呢？'
    elif k==7:
        h=f'平行四边形的底是{n}厘米，底边上的高是{t}厘米。面积是多少？'
        c=f'一个平行四边形的面积为{a*z}平方厘米，底长{z}厘米，另一条边长{a+1}厘米。底边上的高是多少厘米？'
        l=f'底是{n}厘米、高是{t}厘米那题吗？这次已知面积，可以反过来找高。'
        m=f'底乘对应的高才是面积，另一条边不能直接当高。请在图上画出垂线，用面积【除以|乘】底，式子怎么写呢？'
    elif k==8:
        h=f'甲乙同向走，甲每分钟{z+a}米，乙每分钟{z}米。每分钟相距多远？两人同时从同一点出发。'
        c=f'小丽和小明从相距{(2*z+n)*t}米的两地同时相向出发，分别每分钟走{z}米、{z+n}米，多久相遇？'
        l=f'两人从同一点同向走，每分钟分别走{z+a}米和{z}米吗？那时看速度差，这次是相向。'
        m=f'画两支相对的箭头，一分钟合走{z}【＋|−】{z+n}米。总路程要怎样变成相遇时间呢？'
    elif k==9:
        h=f'甲乙相向行走，每分钟走{z}米和{z+a}米，{t}分钟相遇。原来相距多远？'
        c=f'两人同向跑，前面的人每分钟{z}米，后面的人每分钟{z+n}米，相距{n*t}米。几分钟后追上？'
        l=f'相向走了{t}分钟相遇的题吗？那次两人一起缩短距离，这次前面的人也在往前跑。'
        m=f'画两支同向箭头，每分钟缩短{z+n}【−|＋】{z}米。要追完{n*t}米该怎样列式呢？'
    elif k==10:
        h=f'解方程：{a}x+{t}={a*n+t}。'
        c=f'求x：{n}x+{a}x-{t}={(n+a)*z-t}。'
        l=f'方程里有{a}x加{t}那题吗？现在多了一个含x的项，也要让左右两边保持相等。'
        m=f'先把同类项合成（{n}【＋|−】{a}）x。要消去左边的减{t}，等式两边该怎样做呢？'
    else:
        h=f'三人排队拍照，小雨排第一，剩余的有几种排法？另外两人分别是编号{a}和{z}的同学。'
        c=f'{n}名学生排队发言，其中班长必须最后一位发言。共有几种不同的安排？'
        l='小雨固定站第一的拍照题吗？这次固定的是最后一位。'
        m=f'先留出班长的位置，还能自由安排的人数为{n}【−|＋】1。第一个发言的人有几种选法？'
    if no:
        x=i%5+1
        count=[x+2,x]
        lead=f'知识点有交集的{x+2}次练习里，你答对了{x}次。'
        h=''
    else:
        lead='还记得你答对的那道题吗？'+l.replace('吗？','。',1)
        count=None
    return dict(id=f'sim-{k}-{i}',source='constructed',family=k,now='填空: '+c,old='填空: '+h if h else '',count=count,
                prediction=['Recall Failure','Conceptual Gap','Transfer Deficit','Procedural Error'][i%4],**variants(lead+m))
def make(root,d):
    train=root/'outputs/pa_opsd/router_content_opd_20261212_r2/packet/train.jsonl'
    assert sha(train)=='a9504fc6a9332d4e394f1bd0d319df4dd937deed48ada7f4f7b5388ba8b9bfea'
    tr=list(map(json.loads,train.read_text('utf8').splitlines()))
    links={int(x['row']):x for f in ['bridge_review','content_history_links'] for x in csv.DictReader((root/f'data/pa_opsd/{f}.tsv').open(encoding='utf8'),delimiter='\t')}
    real=[]
    for line in (d/'real.tsv').read_text('utf8').splitlines():
        i,txt=line.split(' ',1)
        n=links[int(i)]
        row=tr[int(i)]
        c,rest=row['public'][1]['content'].split('\n学情记录\n')
        assert c.splitlines()[1]=='['+n['qid']+']'
        h=next(x for x in json.loads(rest.split('\n预测诊断')[0])['可引用历史'] if x.startswith('['+n['past']+']'))
        assert h.endswith('正确') and n['past']!=n['qid'] and h.split('时间: ')[1]<c.split('时间: ')[1]
        real.append(dict(id=row['id'],index=int(i),source='real',k=n['past'],**variants(txt)))
    sim=[]; seen=set()
    for k in range(12):
        i=0
        while len([x for x in sim if x['family']==k])<12:
            x=gen(k,i,i%4==3);i+=1
            if (x['now'],x['old']) in seen:continue
            seen.add((x['now'],x['old']));sim.append(x)
    rows=real+sim
    random.Random(132).shuffle(rows)
    assert len(real)==44 and len(rows)==188==len({x['id'] for x in rows})
    (d/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    print(len(rows),len(real),sum(x.get('old')=='' for x in rows),sha(d/'train.jsonl'))
if __name__=='__main__':make(Path.cwd(),Path(sys.argv[1]))
