from .build import *
from html import escape as h
from collections import Counter
import math
LABEL=dict(base='更新前',live='每轮重读',static='冻结反馈',pool='合并单次',ce='正句交叉熵')
def run(o,stage):
    b=o.parent;o.mkdir()
    result=read(b/'score01/results.json')
    f=b/'score01/items.jsonl'
    assert digest(f)==result['hashes'][1]
    by={(t['typ'],t['i'],t['arm']):t for t in rows(f)}
    panel={k:rows(b/(stage+'_in')/(k+'.jsonl')) for k in ['dev','train']}
    weights=[z for z in rows(b/stage/'result/feedback.jsonl') if z['tag']=='live']
    names={'known_good':'重现正句','known_bad':'重现错段','other':'未命中'}
    out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>7B 如何学习旧题事实</title>
<style>body{font:16px/1.7 system-ui;color:#18333b;background:#f5f5ef;margin:auto;max-width:1100px;padding:22px}small{color:#48606a}h1,h2{line-height:1.35}article,details{padding:14px 18px;border:1px solid #d8deda;border-radius:10px;background:white;margin:10px 0}strong{color:#ac4925}b{color:#126357}summary{cursor:pointer;font-weight:650}p{white-space:pre-wrap;overflow-wrap:anywhere}td,th{text-align:left;padding:8px;border-bottom:1px solid #d9dfdf;white-space:nowrap}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}section{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(430px,100%),1fr))}article{margin:0}a{color:#195f70;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:7px}nav a{border:1px solid #bacdca;padding:4px 10px;border-radius:6px}.wide{overflow:auto}summary:hover,a:hover{background:#e3eee9}h3{font-size:1.05em}caption{text-align:left}code{font-size:14px;color:#52656c}.em{font-size:1.15em;background:#e6f2ec;padding:15px}</style>
<body id="top"><small>LONGTUTOR　/　7B 真实参数更新　·　历史陈述的逐轮反馈</small>
<h1>同一句“你做对了”之后，导师会怎样解释？</h1>
<p>开发 24 名学生与训练 8 名学生分开。输入是同一套公开学情和固有预测，没有备课笔记或预填开头。合格要求题号与对错可核、当前提示有效、不代答、无错误类比或编造。具体联系还要求有助于当前数学。Codex 单人遮组核对，非官方分数。</p>''']
    for typ in ['dev','train']:
        head='开发 · 24 名未参与更新的学生' if typ=='dev' else '训练 · 8 人的学习材料与实际回放'
        out.append(f'<h2 id="{typ}">{head}</h2>')
        if typ=='train':out.append('<p>下方权重取决于重新生成的前 80 个词元。“未命中”包含合理改述和新错误。重现正句也不能证明后续数学正确。训练和开发编号独立。</p>')
        out.append('<div class="wide"><table><tr><th>方法</th><th>合格</th><th>具体联系</th><th>旧题错</th><th>无据推断</th><th>新题错</th><th>重读相对该组新增 / 丢失</th></tr>')
        r=result[typ]
        for k,a in LABEL.items():
            if k not in r:continue
            u=r[k]
            out.append('<tr>'+''.join(f'<td>{v}</td>' for v in [a,u['ok'],u['use'],u['history'],u['assume'],u['math'],f"{len(u['gain'])} / {len(u['loss'])}"])+'</tr>')
        out.append('</table></div><p>＋ 为重读组相对冻结反馈新增合格，− 为丢失合格。点击查看原始输入与原文。</p>')
        which=lambda i:{1:'＋',0:'',-1:'−'}[int(by[typ,i,'live']['ok'])-int(by[typ,i,'static']['ok'])]
        cases=sorted(panel[typ],key=lambda t:(not which(t['i']),t['i']))
        out.append('<nav>'+''.join(f"""<a href="#{typ}{i}" onclick="document.getElementById('{typ}{i}').open=true">{which(i)}{i}</a>""" for i in [t['i'] for t in cases])+'</nav>')
        for t in cases:
            i=t['i'];cur=split(t)[0].split('知识点')[0]
            out.append(f'<details id="{typ}{i}"><summary>{which(i)} {i} 号　·　题 {facts(t)[0]}</summary><p>{h(cur)}</p>')
            out.append('<details><summary>各组实际公开输入</summary>'+''.join('<p>'+h(x['content'])+'</p>' for x in t['public'])+'</details>')
            if typ=='train':
                out.append('<div class="em">'+ '　'.join(f"第 {z['rnd']} 轮 {names[z['observed'][str(i)]]} × {z['weights'][str(i)]:.2f}" for z in weights)+'</div>')
                out.append('<h3>训练中直接产生损失的词段</h3>')
                for j,x in enumerate(t['traces']):
                    tag='strong' if j else 'b'
                    label='抑制' if j else '强化'
                    out.append(f'<p><{tag}>{label}　{h(x["target"])}</{tag}><br><small>来源稿号 {x["j"]}　{h(x["reason"])}</small></p>')
            out.append('<section>')
            for k in ['live','static','pool','ce','base']:
                if k not in r:continue
                x=by[typ,i,k];z='b' if x['ok'] else 'strong'
                out.append(f'<article>{LABEL[k]}　<{z}>{x["code"]}</{z}>　<small>稿 {x["j"]}</small><p>{h(x["text"])}</p><small>{h(x["reason"])}</small></article>')
            out.append('</section><a href="#'+typ+'">回本组 ↑</a>　<a href="#top">回页首 ↑</a></details>')
    out.append('</body></html>')
    f=o/'逐人核对.html';s=''.join(out)
    assert s.count('<article>')==len(by)==152 and s.count('<summary>各组实际公开输入')==32
    assert all(h(x['text']) in s for x in by.values())
    f.write_text(s,encoding='utf8')
    write(o/'receipt.json',dict(sha=digest(f),n=len(by),scored=result['hashes'][1]))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
