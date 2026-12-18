"""Local Chinese intervention set. Each row gives two legitimate goals for a single real stem.
The server reads only sanitized calls, with no reference operator or goal pairing.
"""
import sys, random
from .prepare import Path, read, save, sha
from .task import calc, contrast, stamp

SPEC = """
1105 10 6 - 小红增加、小兰用掉之后，两人的邮票总数比原来多几张？ + 两人涉及变动的邮票一共有几张？
1337 40 10 - 这两个观众区现在比原来共少了多少人？ + 有多少人参与了这一轮进场或离场？
2190 18 4 - 通讯员追赶时，每小时能把距离缩短多少千米？ + 追赶一小时，两队走过的路程累计多少千米？
4209 50 40 + 两车都出发以后，每小时能把间距缩短多少千米？ - 第二辆车每小时比第一辆车多走几千米？
5562 75 64 + 两人同时走路时，两人之间的距离每分钟增加多少米？ - 两人同时走路时，李华每分钟比王方多走多少米？
441 50 10 - 暂时移去杏树比柏树多的部分，剩下的两种树共有几棵？ + 假如把柏树补到和杏树一样多，园里这两种树一共几棵？
1296 24 10 - 改成每人发八块，缺口比每人发六块时增加了几块？ + 将两种方案各试一次，两次记录的缺口合计几块？
2119 6 3 * 按第一种方案，剩余玫瑰有几朵？ / 第一种方案里一瓶的花平均分给三人，每人几朵？
1063 10 2 - 从每人发一本变为每人发两本，缺的本数增加了多少？ / 每人发两本的方案所缺的本数是另一方案的几倍？
232 10 6 + 两地一共生产多少台车床？ - 两地生产的车床数量相差几台？
1217 150 50 - 最后两次运输后，煤比第一次运出之后净增多少吨？ / 第二次运进的吨数是第三次运出的几倍？
3641 320 2 - 先把女生中超出整倍数的部分扣掉，此时共有几人？ / 全体学生若平均分成两个出游队，每队有几人？
1332 32 10 - 下车的人离开后、新乘客上车前，车内有乘客多少人？ + 如果这十人改为上车，且暂不考虑另外十六人，此时有乘客多少人？
2278 30 5 - 小林送出画片后自己还有多少张？ / 小林原有画片是送出画片的几倍？
2715 45 2 * 假设全部是孔雀，每只两只脚，这批动物共有几只脚？ - 如果暂时从所有动物中移走两只，还剩几只？
366 25 2 * 假设全是鸡，每只两条腿，笼内一共有多少条腿？ + 若另放进两只动物，笼内的动物一共几只？
2277 6 2 * 巧克力原来一样多，转给乙之后两人相差几块？ / 甲给出的巧克力若平分成两份，一份有几块？
1106 20 10 / 转给壮壮的苹果数量是转完后两人数量差的几倍？ - 送出的数量比转完后的两人数量差多多少个？
5735 266 226 - 明明多算了多少钱？ + 如果把看错的价格和真实价格当成两套不同书的价格，合计多少元？
2287 137 5 - 去掉余数后，正好整除的部分有多大？ + 若原被除数再增加五，新的被除数是多少？
3650 15 4 * 四条边逐边点人数，角上重复计入，记录的总人次是多少？ - 先从第一排调走四人，第一排还剩几人？
4144 180 30 - 三角形内角共一百八十度，先排除一个底角，另外两角共多少度？ / 三角形内角总度数一百八十度相当于几个已知底角？
1035 12 2 / 姐姐比小芳多出两份小芳的年龄，每一份是几岁？ + 如果姐姐再长两岁而小芳仍按今年算，两人所取年龄相差几岁？
1982 100 20 + 给张老师钱后，两位老师一共有几元钱？ / 两人原有的总钱数是新给张老师的钱数的几倍？
"""


def specs(root):
    items=read(root/"cards01/items.json")
    cards=read(root/"cards01/dev.json")
    dev={x["k"] for x in cards}
    used=set()
    for row in SPEC.strip().splitlines():
        k,a,b,op,g,u,h=row.split()
        assert k in dev and k not in used and g!=h
        used.add(k)
        a,b=int(a),int(b)
        assert all(calc(a,s,b).denominator==1 for s in (op,u))
        for j,(gold,wrong,q) in enumerate([(op,u,g),(u,op,h)]):
            yield dict(q=items[k]["stem"],goal=q,a=a,b=b,op=gold,wrong=wrong,
                       alts=[wrong],index=k,goal_index=j,uid=stamp(k+q))
    assert len(used)==24


def main(p):
    keys=list(specs(p))
    panel=p/"cards02"
    panel.mkdir()
    for name in ["dev.json","items.json"]:
        (panel/name).write_bytes((p/"cards01"/name).read_bytes())
    rng=random.Random(1216)
    xs=[]
    for k in keys:
        k["ids"]=[]
        for z in contrast(k,k["wrong"]):
            sid=stamp(str(rng.random())+k["uid"])
            k["ids"].append(sid)
            xs.append(dict(id=sid,**z))
    rng.shuffle(xs)
    assert len(xs)==len(set(x["id"] for x in xs))==192
    save(p/"bridge_keys.json",keys)
    save(panel/"bridge.json",xs)
    save(panel/"manifest.json",dict(files={f.name:sha(f) for f in panel.glob("*.json")}))
    print(len(keys),len(xs))


if __name__=="__main__":
    main(Path(sys.argv[1]))
