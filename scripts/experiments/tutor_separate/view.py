from .audit import *
from html import escape as h
LABEL=dict(plain='普通输入',rule='仅提醒核查',both='两份都看全题',past='旧题单独看',now='新题单独看',split='新旧分别看')
def run(o):
    o.mkdir();b=o.parent
    result=read(b/'score01/results.json')
    people={x['i']:x for x in rows(b/'trial01_in/panel.jsonl')}
    bank={(t['i'],t['tag']):t['text'] for t in rows(b/'trial01/result/notes.jsonl')}
    rows0=rows(b/'score01/items.jsonl')
    by={(x['i'],x['arm']):x for x in rows0}
    assert len(by)==216 and len(bank)==144 and len(people)==36
    out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>新旧题分开看，会教得更好吗</title>
<style>body{font:16px/1.7 system-ui;color:#18333b;background:#f5f5ef;margin:auto;max-width:1100px;padding:22px}small{color:#48606a}h1,h2{line-height:1.35}article,details{padding:14px 18px;border:1px solid #d8deda;border-radius:10px;background:white;margin:10px 0}strong{color:#ac4925}b{color:#126357}summary{cursor:pointer;font-weight:650}p{white-space:pre-wrap;overflow-wrap:anywhere}td,th{text-align:left;padding:8px;border-bottom:1px solid #d9dfdf;white-space:nowrap}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}section{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(430px,100%),1fr))}article{margin:0}a{color:#195f70;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:7px}nav a{border:1px solid #bacdca;padding:4px 10px;border-radius:6px}.wide{overflow:auto}summary:hover,a:hover{background:#e3eee9}</style>
<body id="top"><small>LONGTUTOR　/　训练池　·　冻结 7B　·　36 名学生</small>
<h1>新旧题分开看，会教得更好吗？</h1>
<p>先对比两份都看全题和新旧分别看。两组都让同一个导师写两份笔记，最终也都看到完整学情。整稿合格要求核实历史题号与对错、数学成立、给出可执行提示、无臆断且不代答。具体联系还要求用旧题的事实帮助理解本题。单人遮组复核，非官方评分。</p>
<div class="wide"><table><tr><th>备课方式</th><th>筛查 / 24</th><th>复核 / 12</th><th>合格 / 36</th><th>具体联系</th><th>错讲新题</th><th>错讲历史或类比</th><th>臆断</th></tr>''']
    c=result['cells']
    for k,name in LABEL.items():
        y=c['all'][k]
        out.append('<tr>'+''.join(f'<td>{v}</td>' for v in [name,c['screen'][k]['ok'],c['confirm'][k]['ok'],y['ok'],y['use'],y['math'],y['history'],y['assume']])+'</tr>')
    out.append('</table></div><h2>按学生逐题核对</h2><p>＋ 代表分开看后合格，− 代表原先合格而分开看后失去。参照组为两份都看全题。点击编号可展开原稿。</p>')
    which=lambda i:{1:'＋',0:'',-1:'−'}[int(by[i,'split']['ok'])-int(by[i,'both']['ok'])]
    out.append('<nav>'+''.join(f"""<a href="#r{i}" onclick="document.getElementById('r{i}').open=true">{which(i)}{i}</a>""" for i in people)+'</nav>')
    for i,t in people.items():
        part='筛查' if by[i,'plain']['group']=='screen' else '严格复核'
        out.append(f'<details id="r{i}"><summary>{which(i)} {i} 号　{part}　·　题 {h(str(t["current"]))}</summary><p>{h(split(t)[0])}</p>')
        out.append('<details><summary>完整公开输入</summary>'+''.join('<p>'+h(m['content'])+'</p>' for m in t['public'])+'</details>')
        out.append('<details><summary>四份备课原文</summary><section>')
        for k,title in zip(TAGS,['旧题 · 看全','旧题 · 单看','新题 · 看全','新题 · 单看']):
            out.append(f'<article>{title}<p>{h(bank[i,k])}</p></article>')
        out.append('</section></details><section>')
        for k in ['both','split','past','now','plain','rule']:
            t0=by[i,k];z='b' if t0['ok'] else 'strong'
            out.append(f'<article>{LABEL[k]}　<{z}>{t0["code"]}</{z}>　<small>稿 {t0["j"]}</small><p>{h(t0["text"])}</p><small>{h(t0["reason"])}</small></article>')
        out.append('</section><a href="#top">返回汇总 ↑</a></details>')
    out.append('</body></html>')
    f=o/'逐题核对.html';f.write_text(''.join(out),encoding='utf8')
    write(o/'receipt.json',dict(sha=digest(f),scored=digest(b/'score01/items.jsonl'),n=len(by)))
if __name__=='__main__':run(Path(sys.argv[1]))
