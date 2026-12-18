"""Contrasts kept out of all messages and training passes. Only the first divergent token is read."""
# No model output is modified. First pair checks an old condition. Second checks a distinct role/step.
OLD={
 "770":("旧题[770]里，男生31人，比女生人数的2倍","少","多","5人。"),
 "3816":("旧题[3816]里，被减数末尾多写了一个0，差变成了原来的","36","10","倍。"),
 "3815":("旧题[3815]里，写错的是","被减数","减数","的十位和个位。"),
 "1104":("旧题[1104]里，拿走乒乓球后，两种球的总数","变少","不变","。"),
 "2277":("旧题[2277]里，甲给乙巧克力之后，甲手里的巧克力","变少","变多","了。"),
 "2423":("旧题[2423]里，商为7，余数是","0","8","。"),
 "2426":("旧题[2426]里，一个数除以7，商是15，余数是","6","3","。"),
 "2424":("旧题[2424]里，两个数相除，商为49，余数是","8","19","。"),
 "2286":("旧题[2286]里，一个数除以5，余数最大是","4","5","。")}
NOW={
 "3261":("这次要得到女生人数的两倍，应该用27","加","减","3。"),
 "3817":("这次减数漏写个位的0，被减数不变，差会变","大","小","。"),
 "1101":("这次小青送给大朋4块巧克力后，两个人的巧克力总数","不变","减少","。"),
 "1102":("这次姐姐送给妹妹6个发卡后，两人相差的个数比原来","少","多","了。"),
 "1120":("这次求被除数和除数的和，应该从415里","减去","加上","商和余数。"),
 "1125":("这次把被除数和除数同时扩大10倍，余数应该","乘10","不变","。"),
 "2288":("这次若把除数设为x，被除数就等于49x","加","减","19。"),
 "2291":("这次有余数，余数必须","小于","大于","17。")}

def validate():
    assert 3240==90*36!=90*10 and 2*((27+3)//2)-3==27
    assert 134-120==14 and 134-12==122>14 and 96-38==58
    assert 520-20<520 and (12-4)+(20+4)==32 and (20+4)==3*(12-4)
    assert (20-6)-(5+6)==3<20-5 and 12-6<12 and 12+6==3*(12-6)
    assert 415-4-8==324+79 and divmod(324,79)==(4,8)
    assert divmod(42,6)==(7,0) and divmod(111,7)==(15,6)
    assert divmod(2360,48)==(49,8) and 2360+48==2408
    assert divmod(1979,40)==(49,19) and 1979+40==2019
    assert all(divmod(10*(4*x+3),10*x)==(4,30) for x in range(4,105))
    assert max(range(1,5))==4 and max(range(1,17))==16

def candidates(r):
    return {"history":OLD[r["anchor"]],"current":NOW[r["q"]]}

def contrast(tok,pieces):
    head,good,bad,tail=pieces
    texts=[head+t+tail for t in (good,bad)]
    ids=[tok.encode(s,add_special_tokens=False) for s in texts]
    i=next(j for j,(a,b) in enumerate(zip(*ids)) if a!=b)
    assert i>0 and ids[0][:i]==ids[1][:i]
    assert all(tok.decode(t)==s for t,s in zip(ids,texts,strict=True))
    return dict(prefix=ids[0][:i],right=ids[0][i],wrong=ids[1][i],texts=texts,position=i+1)
