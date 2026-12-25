"""One real training trace. Verify the inputs, update and the published numerical example."""
import sys,math,copy,itertools
from . import R,rows,read,dump,sha,encode,engine,prompt,EOS
from .plan import verify,DATA,AUD,SPECS

def case(tag):
    assert 'revision' in verify()
    full=read(R/'full_check01/verified.json');receipts=read(R/'receipt01/verified.json')
    assert receipts['check']==sha(R/'full_check01/verified.json')
    x=rows(DATA/'fit.jsonl')[71];m=rows(AUD/'materials.jsonl')[71]
    fx=m['first'];assert x['q']==m['q']=='1840' and x['i']==71 and fx['kind']=='M'
    assert fx['quote'] in fx['negative'] and '其中只有12是3的倍数' in fx['raw_why']
    assert '其中只有12' not in str(x) and fx['raw_first']==fx['first']
    assert (fx['reason']+'\n'+fx['fact']) in x['extra']
    digits=[0,1,4,7,9]
    sums=[sum(digits)-q for q in digits]
    assert [v for v in sums if v%3==0]==[21,12]
    choices=sorted(int(''.join(map(str,p))) for p in itertools.permutations(digits,4) if p[0] and sum(p)%3==0)
    assert len(choices)==42 and len(set(choices))==42
    assert str(choices[4]) not in m['demo']+str(x['teacher'])+x['extra']+fx['first']
    d=R/tag;d.mkdir()
    cells=[];notes={}
    for k in list(SPECS)[2:]:
        mode,online,extra=SPECS[k]
        h=R/full['runs'][k];j=read(h/'verified.json')
        assert sha(h/'verified.json')==full['artifacts'][k] and j['teacher_unchanged']
        p=h/'result/rollouts.jsonl';steps=p.with_name('steps.jsonl')
        assert sha(p)==j['artifacts'][p.name] and sha(steps)==j['artifacts'][steps.name]
        r=rows(p)[71];batch=rows(steps)[17]
        assert r['id']==x['id'] and r['i']==71 and batch['batch']==18 and batch['examples']==4
        assert r['prompt']==prompt(x['public']) and r['student_offset']==len(r['prompt'])-1
        mask=len(r['keep'])-sum(r['keep'])
        if mode=='first':
            assert mask==110 and fx['prefix']==r['gold'][:mask] and engine().decode(fx['prefix'])==fx['pre']
            assert r['gold'][mask:]==encode(fx['first']) and r['keep']==[0]*110+[1]*32
        else:
            assert mask==0 and r['gold']==encode(m['demo'])+[EOS] and sum(r['keep'])==66
        assert all(z==0 for z in r['ce_gradient'][:mask])
        assert max(r['ce_gradient'][mask:])>0 and r['extra']==extra and batch['updated']
        assert r['ce_weight']==(.5 if online else 1) and r['kl_weight']==(.5 if online else 0)
        if online:
            t=copy.deepcopy(x['teacher'])
            if extra:t[1]['content']+=x['extra']
            assert r['teacher']==prompt(t) and r['teacher_offset']==len(r['teacher'])-1
            assert r['kl_range']==[0,len(r['tokens'])] and len(r['kl_gradient'])==len(r['tokens'])
            assert batch['teacher_logits_equal'] and math.isclose(r['loss'],.5*(r['ce']+r['kl']))
        else:assert r['kl'] is None and r['loss']==r['ce']
        notes[k]=dict(ce=r['ce'],kl=r['kl'],loss=r['loss'],grad=batch['grad'],
            student=len(r['prompt']),teacher=len(r['teacher'] or []),rollout=len(r['tokens'] or []),
            ce_nonzero=sum(v>0 for v in r['ce_gradient']),kl_nonzero=sum(v>0 for v in r['kl_gradient']),
            current=r['response'],step=18,source=sha(p),mask=mask)
        cells.append('|'+k.upper()+'|'+str(sum(r['keep']))+'|'+str(mask)+'|'+str(len(r['teacher'] or []))+'|'+str(len(r['tokens'] or []))+'|'+f"{r['ce']:.5f}|"+(f"{r['kl']:.5f}" if online else '—')+f"|{r['loss']:.5f}|")
    t=notes['b6'];v=notes['b2']
    assert t['teacher']==631 and t['student']==386 and t['teacher']>v['teacher']
    b6=t['current'].strip()
    doc=f"""# 第 72 人遇到的数学问题，怎样变成两项训练信号

[逐份核验页](audit_view01/128份材料核验.html) · [实际输入](data02/fit.jsonl) · [B6 自写回复](b6_full01/result/rollouts.jsonl) · [优化器记录](b6_full01/result/steps.jsonl) · [逐组数值](example01/verified.json)

## 为什么只用了 DeepSeek 纠正中的一部分

从 0、1、4、7、9 中挑四个数字组成四位数，从小到大排列能被 3 整除的数，找出第 5 个。这名孩子做错了。卡上另有一道奇偶性题，他约 100 分钟前答对了。记录没有写他怎么想。

旧版 7B 导师说“{fx['quote']}”。DeepSeek 建议每次去掉一个数字，理由里却写了“其中只有12是3的倍数”。逐个核可以发现，两边都漏了 21。

|去掉|0|1|4|7|9|
|---|---:|---:|---:|---:|---:|
|剩下的和|21|20|17|14|12|
|能被 3 整除|能|否|否|否|能|

去掉 0 和去掉 9 都成立。保留 0 时还要避免它排在千位。两种情况合计有 {len(choices)} 个符合条件的四位数。下面列出的训练目标都留给学生自己排序。

## 第一项，直接教模型怎样替换旧稿中的一句

B3、B4、B6 保留 7B 旧稿到错误段落前的 110 个词元作上下文。这些位置对 CE 的直接梯度为零，旧句不再接入目标。旧稿里的“刚才”并不精确，也没有直接教模型说这句话。新目标只包含下面这 32 个词元，没有结束符。

> {fx['first']}

B1、B2、B5 则学这份完整稿，共 66 个词元，含结束符。

> {m['demo']}

## 第二项，让同源教师沿学生这次新写的回复给出下一词分布

在 B6 的第 18 批，学生已经更新 17 次。它只读 {t['student']} 个词元的公开输入，包括当前题、学情卡、预测的迁移不足和类比迁移策略。它本次自己写的是下面这一稿。

> {b6.replace(chr(10),chr(10)+'> ')}

同一份 SFT420 初始化的冻结教师先读相同输入，加上备课共 {v['teacher']} 个词元。基础备课已经建议逐个去掉数字。B6 的教师再读核实后的旧稿提醒，共 {t['teacher']} 个词元。

> {x['extra'].strip().replace(chr(10),chr(10)+'> ')}

教师和学生从这条新回复的第一个位置开始，每次都接同样的已生成前文。每个位置在整个词表上按教师概率加权，计算正向 KL。{t['rollout']} 个采样位置中，{t['kl_nonzero']} 个直接梯度范数非零。首八词与其余位置同权。DeepSeek 没有给出这些词表概率。这里没有第二次回答，也没有调用 DeepSeek 检查当稿。

## 回传里实际记录了什么

|组|CE 位置|旧稿遮罩|教师输入|KL 位置|CE 均值|KL 均值|单人损失|
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(cells)}

B6 的单人损失是 0.5 × {t['ce']:.6f} 加 0.5 × {t['kl']:.6f}，合计 {t['loss']:.6f}。四人平均时，这一人贡献 {t['loss']/4:.6f}。合并后的裁剪前梯度范数为 {t['grad']:.6f}，阈值为 1，学习率为 0.00005。学生的 LoRA 有更新，固定教师复查通过。直接监督的 {t['ce_nonzero']} 个位置实测梯度非零。

同一行的 CE 和 KL 使用不同回复。各组在此前 17 步已经可能学到不同内容，不能靠本表的损失大小推断谁教得更好。要隔离教师反馈是否进入 KL，另查看[第三批首次出现纠正的两个人](branches01/rows.jsonl)。真正的效果取决于无特权的 140 人独立首答。
"""
    target=R/'第72人怎样训练.md'
    with target.open('x',encoding='utf8',newline='\n') as f:f.write(doc)
    dump(d/'verified.json',dict(api=0,example=72,check=sha(R/'full_check01/verified.json'),inputs=sha(DATA/'fit.jsonl'),
        script=sha(__file__),report=sha(target),trace=notes,valid=len(choices)))
    print('real trace',t['ce_nonzero'],t['rollout'],t['kl_nonzero'])
if __name__=='__main__':case(sys.argv[1])
