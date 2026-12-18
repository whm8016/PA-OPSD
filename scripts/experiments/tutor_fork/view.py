"""Local report of all matched interventions. No network calls."""
from .bank import *
from html import escape
def run(o):
    o.mkdir();b=o.parent
    z=rows(b/'paired01/paired.jsonl');cells=rows(b/'controls01/per_student.jsonl')
    labels={(t['i'],t['name']):t for t in rows(B/'impact02/labeled.jsonl')}
    ts={t['i']:t for t in rows(B/'drop01_in/train.jsonl')}
    e=read(b/'evidence01/fork.json')
    out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>训练损失下降后，学生听到了什么</title>
<style>body{font:16px/1.75 system-ui;color:#203944;background:#f5f4ef;max-width:1020px;padding:22px;margin:auto}h1,h2{line-height:1.4}h2{margin-top:38px}article,details{border:1px solid #d8deda;background:white;padding:15px 19px;border-radius:10px;margin:12px 0}p{white-space:pre-wrap}summary{font-weight:600;cursor:pointer}strong{color:#9c452e}b{color:#166659}mark{background:#ffe0ab}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(365px,100%),1fr));gap:14px}small{color:#526570}td,th{padding:7px;text-align:left;border-bottom:1px solid #dbdfd9}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}.t{overflow:auto}</style>
<small>LongTutor　/　Qwen2.5-7B　/　原始两步训练的逐项干预</small>
<h1>少训练一名学生，会改变什么？</h1>
<p>每人对应一对 7B 实验，唯一设定差异是这一人的损失是否计入反向传播。保留后，8 人的提示段交叉熵都更低，完整辅导合格的仍是 149 和 48 号。这里“合格”指原审阅未见明确错误。存疑保留在分母。</p>
<h2>同一学生的两个不同问题</h2>
<p>263 号的旧题中，巨嘴怪比大嘴怪多吃 10 个。新题中，蛋君比蛋妹的两倍多 6 个。下面两组都学习了 263 号的提示，差别在前一批是否计入 149 号。</p><section>''']
    for v in rows(b/'evidence01/interventions.jsonl'):
        if v['tag'] not in ['full','omit149']:continue
        txt=escape(v['text']).replace(escape(v['eq']),'<mark>'+escape(v['eq'])+'</mark>')
        out.append(f'<article>{"完整训练" if v["math"] else "取消 149 的训练项"} · 263 目标损失 {v["before"]:.4f} → {v["after"]:.4f}<p>{txt}</p><strong>整稿未通过</strong> · {"方程正确，前面角色对错了" if v["math"] else "角色和方程都错了"}</article>')
    out.append('</section><h2>逐一取消本人训练项</h2><p>下表每一行改为取消本人。因变量为他自己提示段的交叉熵，越低越好。另列取消同批另外三人的平均变化，正数表示取消后变差。</p><div class="t"><table><tr><th>学生</th><th>更新前</th><th>完整组</th><th>取消本人</th><th>取消本人减完整</th><th>取消他人减完整</th></tr>')
    for v,c in zip(z,cells,strict=True):
        assert v['i']==c['i']
        out.append(f'<tr><td>{v["i"]}</td><td>{v["pre"]:.4f}</td><td>{v["full"]:.4f}</td><td>{v["omit"]:.4f}</td><td>{v["effect"]:+.4f}</td><td>{c["other_gap"]:+.4f}</td></tr>')
    out.append('</table></div><h2>逐人展开核对完整回复</h2>')
    def label(code):return '<b>合格</b>' if code=='ok' else '<strong>'+('存疑' if code=='unclear' else '未通过')+'</strong>'
    for x in z:
        i=x['i'];t=ts[i]
        out.append(f'<details><summary>{i} 号　完整 {label(x["full_label"])}　取消本人 {label(x["omit_label"])}</summary><p>{escape(split(t)[0])}</p><details><summary>实际公开消息</summary>'+''.join('<p>'+escape(v['content'])+'</p>' for v in t['public'])+'</details><article>有梯度的提示段<p>'+escape(x['hint'])+'</p></article><section>')
        for arm,title in [('full','完整组'),('omit'+str(i),'取消本人')]:
            a=labels[i,arm];out.append(f'<article>{title} · {label(a["code"])}<p>{escape(a["text"])}</p><small>{escape(a["note"])}</small></article>')
        out.append('</section></details>')
    out.append('<p>首批学生的损失在第一步后测量，整稿在两步后生成。第二批学生两种读出都在第二步后。合格判定沿用原始单人审核，不能替代官方评分。</p></html>')
    f=o/'八人配对.html';f.write_text(''.join(out),encoding='utf8')
    u=f.read_text(encoding='utf8');assert u.count('<article>')==26 and all(escape(v[k]) in u for v in z for k in ['full_raw','omit_raw'])
    write(o/'check.json',dict(n=len(z),sha=digest(f)))
if __name__=='__main__':run(Path(sys.argv[1]))
