from .bank import *
from .deployment import ARMS
from html import escape as h
LABEL=['起点','两词比较','乘号交叉熵','方程交叉熵','原提示复训']
def run(o):
    o.mkdir();b=o.parent
    s=read(b/'direct_score01/summary.json')['arms']
    people={t['i']:t for t in rows(b/'direct01/people.jsonl')}
    xs=rows(b/'direct_score01/items.jsonl')
    ws={t['arm']:t for t in rows(b/'weights_check01/verified.jsonl')}
    by={(v['i'],v['tag']):v for v in xs};assert len(by)==110
    sel=[263,259,165,110,61,60]+[i for i in people if i not in (263,259,165,110,61,60)]
    assert len(sel)==22
    out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>7B 导师一步更新后会怎么教</title>
<style>body{font:16px/1.75 system-ui;color:#213944;background:#f6f6f2;margin:auto;max-width:1100px;padding:24px}small{color:#4b6471}h1,h2{line-height:1.35}article,details{padding:14px 18px;border:1px solid #d8deda;border-radius:10px;background:white;margin:10px 0}strong{color:#ae4222}b{color:#146653}summary{cursor:pointer;font-weight:650}p{white-space:pre-wrap}td,th{text-align:left;padding:7px;border-bottom:1px solid #d9dfdf}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}section{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr))}article{margin:0}a{color:#195f70;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:5px;margin:16px 0}nav a{background:#e5eeea;padding:3px 10px;border-radius:6px}details{scroll-margin-top:10px}.wide{overflow:auto}em{color:#826730;font-style:normal}</style>
<small>LongTutor　/　7B 实际更新　/　训练池　/　2026.12.17</small><h1>方程写对了，整段辅导也会变好吗？</h1>
<p>只用 263 号的一例做四组各一步更新。下面是 22 人在相同公开输入下的完整回复。总分按人计，存疑保留在分母。分差仅指固定原前文时乘号减加号的原始分数，同一前文越长的模型未必教得越好。</p>
<div class="wide"><table><tr><th>方法</th><th>监督词元</th><th>分差</th><th>263 号沿用原前文</th><th>合格</th><th>新增 / 丢失</th><th>存疑</th></tr>''']
    for name,tag in zip(LABEL,ARMS):
        u=s[tag];w=ws.get(tag,dict(labels=0,gap=0))
        out.append(f'<tr><td>{name}</td><td>{w["labels"]}</td><td>{w["gap"]:+.3f}</td><td>{u["target"]["common"]}/64</td><td>{u["ok"]}/22</td><td>{len(u["gain"])} / {len(u["loss"])}</td><td>{u["unclear"]}</td></tr>')
    out.append('</table></div><h2>先看 263 号旧题和新题</h2><p>旧题里巨嘴怪比大嘴怪多吃 10 个。新题里蛋君买了 24 个，是蛋妹的两倍多 6 个。两道题数量更大的分别是巨嘴怪和蛋君。说“把巨嘴怪换成蛋妹”会把角色讲反。</p>')
    out.append('<details><summary>实际训练材料与零更新交叉结果</summary><p>前三组共同前文\n'+h(Tokenizer.from_file(str(TOK)).decode(read(b/'probe01_in/choice.json')['prefix']))+'</p><p>第四组复训的旧提示\n'+h(read(b/'evidence01/fork.json')['task']['hint'])+'</p>')
    for r in rows(b/'probe01/result/cross.jsonl'):
        out.append(f'<p>{r["model"]} / {r["operator"]}　{h(r["content"])}</p>')
    out.append('</details><nav>'+''.join(f'<a href="#r{i}" onclick="document.getElementById(\'r{i}\').open=true">{i}</a>' for i in sel)+'</nav>')
    def mark(x):
        if x['ok']:return '<b>合格</b>'
        if x['code']=='unclear':return '<em>存疑</em>'
        return '<strong>未通过</strong>'
    for i in sel:
        t=people[i]
        out.append(f'<details id="r{i}" {"open" if i==263 else ""}><summary>{i} 号　{h(split(t)[0].split("知识点")[0])}</summary>')
        out.append('<details><summary>查看全部普通输入</summary>'+''.join('<p>'+h(u['content'])+'</p>' for u in t['public'])+'</details><section>')
        for tag,name in zip(ARMS,LABEL):
            v=by[i,tag]
            out.append(f'<article>{name} · {mark(v)} · 稿 {v["j"]}<p>{h(v["text"])}</p><small>{h(v["note"])}</small></article>')
        out.append('</section></details>')
    out.append('<p>Codex 单人按遮蔽组别原稿核对。题目重复且目标事后挑选，本结果仅限训练机制排查。不能据此声称跨题提升或官方成绩变化。</p></html>')
    f=o/'逐题核对.html';f.write_text(''.join(out),encoding='utf8')
    z=f.read_text(encoding='utf8')
    assert z.count('<article>')==110 and all(h(x['text']) in z for x in xs)
    write(o/'receipt.json',dict(n=len(xs),sha=digest(f)))
if __name__=='__main__':run(Path(sys.argv[1]))
