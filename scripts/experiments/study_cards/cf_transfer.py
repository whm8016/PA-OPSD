"""Operator transfer under a 2 x 2 intervention. No supervision in model prompts."""
import json,random,hashlib,sys
from pathlib import Path
def case(k,i,u):
    rng=random.Random(41875+277*i+k)
    a=rng.randint(3,8)
    b=13+4*((i*5+k)%6)+2*rng.randrange(2)+int(i>=10)
    c=rng.randint(2,8)
    if k==0:
        # Larger is a times the smaller.
        return (f'合唱团人数是舞蹈队的{a}倍。两个队一共{b*(a+1)}人。' if not u else f'合唱团人数是舞蹈队的{a}倍。合唱团多{b*(a-1)}人。')+'舞蹈队有多少人？',f'大数有{a}份。题目直接给的人数对应的份数是{a}','＋−','1'
    if k==1:
        return f'小林要找一个数。他把这个数{"减掉" if not u else "加上"}{a}，结果是{b}。这个数是多少？',f'从结果倒推，原来的数可以写成{b}','＋−',str(a)
    if k==2:
        return f'小梅有{b}张卡片，小玲比她{"多" if not u else "少"}{a}张。小玲有几张？',f'小玲的张数可以写成{b}','＋−',str(a)
    if k==3:
        # remaining and deficit
        return f'给{b}位队员每人发{a}枚徽章，{"发完后多出" if not u else "还缺"}{c}枚。原来有多少枚徽章？',f'实际总数可以写成{b}×{a}','＋−',str(c)
    if k==4:
        return f'食堂原有一些面粉，{"用掉" if not u else "购进"}{c}袋后有{b}袋。最初有几袋？',f'根据现在的数量还原，最初是{b}','＋−',str(c)
    if k==5:
        direct='相向而行' if not u else '同向而行，骑得快的在后面'
        return f'两位骑手分别每分钟骑{b*3+a}米和{b*3}米，开始时相距{b*5}米。两人{direct}，什么时候相遇？',f'一分钟内两人之间的距离缩短了{b*3+a}','＋−',str(b*3)
    if k==6:
        return f'算减法时，小雨把{"被减数" if not u else "减数"}从{b}看成{b+a}，差还大于零。差有什么变化？','只看这一个错误，算出来的差会偏','大小','。'
    if k==7:
        return f'两人做口算，把同一个两位数{b}写成了{b+a}。如果这个数是{"减数" if not u else "被减数"}，错误结果要如何还原？','要还原正确结果，应让算出来的差再','加减',str(a)
    if k==8:
        return (f'一块三角形布料，底边{b}厘米，对应高{a}厘米。怎样求面积？' if not u else f'一块三角形布料，面积{b*a}平方厘米，底边{a}厘米。怎样求对应的高？'),(('从底的长度写起，第一步列成'+str(b) if not u else f'先将面积扩大一倍，再列成{b*a}×2')),'×÷',str(a)
    if k==9:
        return (f'一台打印机每分钟印{b}页，{c}分钟共印几页？' if not u else f'一台打印机每分钟印{b}页，一共印了{b*c}页。工作了几分钟？'),('求总页数，列式为'+str(b) if not u else '求所用时间，列式为'+str(b*c)),'×÷',str(c if not u else b)
    if k==10:
        return (f'一批彩笔每{a}支装成一盒，装了{b}盒后剩{c%a}支。共有几支？' if not u else f'共有{a*b+c%a}支彩笔，每{a}支装成一盒，剩{c%a}支，装了几盒？'),('先找装进盒内的支数，可以写成'+str(b) if not u else f'盒数可以列式（{a*b+c%a}−{c%a}）'),'×÷',str(a)
    if k==11:
        return f'一件商品原来标价{b}元，现在{"上调" if not u else "下调"}了{c}元。买{a}件的价格怎么算？',f'先求新单价，列成{b}','＋−',str(c)
    if k==12:
        return f'某数的{a}倍{"少" if not u else "多"}{c}是{a*b+(-1 if not u else 1)*c}。某数是多少？',f'先把{a}倍的量还原，可以列出{a*b+(-1 if not u else 1)*c}','＋−',str(c)
    if k==13:
        return f'小赵送给小钱{a}枚邮票后，小赵仍比小钱多{b}枚。' + ('原来两人差几枚？' if not u else f'如果小赵再给小钱{c%5+1}枚，还相差几枚？'),f'从目前的差出发，要得到所问的差，可以写成{b}','＋−',f'2×{a if not u else c%5+1}'
    if k==14:
        return f'两个班各自排队。甲班{b}人，乙班{a}人。'+('从两个班各选一名组成搭档，搭档有几种？' if u else '从两个班一共选一人发言，共有几种选法？'),f'把两班的人数用合适的运算联系起来，列为{b}','＋×',str(a)
    if k==15:
        return (f'一个长方形边长分别为{b}和{a}厘米，半周长怎样求？' if not u else f'一个长方形边长分别为{b}和{a}厘米，面积怎样求？'),f'根据题目所求的量，先写成{b}','＋×',str(a)
    raise ValueError(k)
def build():
    rows=[]
    for k in range(16):
        for i in range(6):
            j=i+11
            while any(case(k,i,u)[0]==case(k,j,v)[0] for u in (0,1) for v in (0,1)):j+=1
            for old in range(2):
                h,t,c,d=case(k,j,old)
                for now in range(2):
                    q,w,ops,f=case(k,i,now)
                    assert ops==c and h!=q
                    rows.append(dict(id=f'{k}-{i}-{old}-{now}',family=k,rep=i,old=h,now=q,
                       hist=f'还记得之前答对的那道题吗？那时，{t}',cur=f'还记得之前答对的那道题吗？现在，{w}',options=ops,
                       old_suffix=d,new_suffix=f))
    return rows
def run(out,arms):
    import torch
    from cf_public import init,prompt,ids,ROOT,b
    rows=build()
    out.mkdir()
    m,tok,revision=init()
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    rr=[]
    for r in rows:
        msg=prompt(r['now'],r['old'],'Transfer Deficit',sysmsg)
        p=ids(tok,msg)
        for part in ['hist','cur']:
            ctx=tok.encode(r[part],add_special_tokens=False)
            options=[tok.encode(ch,add_special_tokens=False) for ch in r['options']]
            assert all(len(x)==1 for x in options)
            assert all(tok.decode(ctx+x)==r[part]+z for x,z in zip(options,r['options']))
            rr.append(dict(id=r['id'],part=part,p=p+ctx,opt=[x[0] for x in options]))
    def dump(file,v):file.write_text(json.dumps(v,ensure_ascii=False),encoding='utf8')
    dump(out/'inputs.json',rr)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for arm in arms:
            cfg={'revision':revision,'script':b.data.digest(Path(__file__)),'arm':arm}
            if arm!='base':
                d=Path(arm)/'adapter'
                cfg['sha']=b.data.digest(d/'adapter_model.safetensors')
                assert cfg['sha']==b.data.read_json(d.parent/'receipt.json')['sha']
                m.load_adapter(d,adapter_name=arm)
                m.set_adapter(arm)
            else:assert arm==arms[0]
            m.eval()
            scores=[]
            for i in range(0,len(rr),16):
                sub=rr[i:i+16]
                width=max(len(x['p']) for x in sub)
                pad=[width-len(x['p']) for x in sub]
                seq=torch.tensor([[tok.eos_token_id]*n+x['p'] for n,x in zip(pad,sub)],device='cuda')
                mask=torch.tensor([[0]*n+[1]*len(x['p']) for n,x in zip(pad,sub)],device='cuda')
                v=m(input_ids=seq,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[:,0].float()
                opt=torch.tensor([x['opt'] for x in sub],device='cuda')
                vv=v.log_softmax(-1).gather(1,opt)
                if i==0:
                    direct=m(input_ids=torch.tensor([sub[0]['p']],device='cuda'),logits_to_keep=1,use_cache=False).logits[0,0].float().log_softmax(-1)[opt[0]]
                    cfg['maxdiff']=(direct-vv[0]).abs().max().item()
                    assert cfg['maxdiff']<.5
                scores.extend(vv.tolist())
            dump(out/(arm+'.json'),dict(config=cfg,scores=scores))
            print(arm,len(scores),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
