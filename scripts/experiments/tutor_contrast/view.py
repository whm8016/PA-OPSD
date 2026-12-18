"""Standalone local view. No remote assets, no implicit sorting of candidates by outcome."""
from html import escape as h
from .plan import Path,sys,rows,read,split,digest,write
def render(o):
    o.mkdir();b=o.parent
    results=read(b/'score01/results.json')
    lock=read(b/'review_lock.json')
    assert results['review']==lock['review'] and results['script']==lock['gate']
    assert digest(b/'trial02_in/manifest.json')==lock['trial']
    z=rows(b/'score01/judgments.jsonl')
    r=read(b/'skill_review.json')
    notes=rows(b/'probe01/result/skills.jsonl')
    tasks={v['i']:v for v in rows(b/'trial02_in/targets.jsonl')}
    labels=dict(plain='普通输入',general='通用核查',single='仅成功',pair='正误对照',flip='颠倒标记',swap='错配经验')
    parts=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LongTutor · 跨代原稿与异题验证</title>
<style>body{font:16px/1.75 system-ui;color:#1c3541;margin:auto;background:#faf9f5;max-width:1050px;padding:24px}h1,h2{letter-spacing:-.02em;line-height:1.35}summary{cursor:pointer;font-weight:650;padding:10px}details,article{margin:12px 0;background:white;padding:12px 18px;border:1px solid #d4d9d5;border-radius:10px}nav{position:sticky;top:0;background:#faf9f5;padding:10px 0}a{color:#205f6c;margin-right:1em}p{white-space:pre-wrap}b{color:#187262}strong{color:#ac4726}small{color:#526476}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:12px}h2{scroll-margin-top:80px;border-top:1px solid #ccc;padding-top:20px}article{margin:4px 0}table{width:100%;text-align:left;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #dedede}</style>
<small>LongTutor　/　7B 冻结教师　/　训练池独立题　/　2026.12.17</small>
<h1>模型从自己前后不一致的讲解中学到了什么？</h1>
<p>展开每道新题，看同一位学生收到的六份完整回复。通过要求数学步骤成立且可执行，学情陈述有据，没有代答。Codex 单人按遮蔽组别的原稿核对。每组 10 道迁移题和 2 道边界题，分母保留相同回答。没有更新参数。</p>
<table><tr><th>条件</th><th>迁移通过</th><th>边界通过</th><th>正误对照相比该组多对 / 多错（迁移）</th></tr>''']
    for a,l in labels.items():
        m=results['main'][a];c=results['boundary'][a]
        parts.append(f"<tr><td>{l}</td><td>{m['ok']}/10</td><td>{c['ok']}/2</td><td>{len(m['pair_gain'])} / {len(m['pair_loss'])}</td></tr>")
    ss=rows(b/'probe01_in/source.jsonl')
    parts.append('</table><nav>'+''.join(f'<a href="#s{x["i"]}">来源 {x["i"]}</a>' for x in ss)+'</nav>')
    def flag(ok):return '<b>通过</b>' if ok else '<strong>未通过</strong>'
    for x in ss:
        i=x['i']
        parts.append(f'<h2 id="s{i}">来源 {i}　扩大验证资格 {flag(results["gate"][str(i)]["advance"])}</h2><p>{h(x["problem"])}</p><section>')
        for field,k,l in [('positive','correct_round','原有正确片段'),('negative','error_round','后来出错的片段')]:
            parts.append(f'<article>第 {x[k]} 轮 · {l}<p>{h(x[field])}</p></article>')
        parts.append('</section>')
        for note in notes:
            if note['i']!=i:continue
            arm=note['mode'];ok,why=r[str(i)][arm]
            parts.append(f'<article>{labels[arm]} · 经验核对 {flag(ok)}<p>{h(note["text"])}</p><small>{h(why)}</small></article>')
        for q in x['targets']:
            t=tasks[q]
            parts.append(f'<details><summary>{"边界" if t["boundary"] else "迁移"} · 学生 {q}　{h(split(t)[0].split("知识点")[0])}</summary>')
            parts.append('<details><summary>普通输入的全部可见记录</summary>'+''.join('<p>'+h(m['content'])+'</p>' for m in t['public'])+'</details><section>')
            for v in z:
                if v['i']==q:parts.append(f'<article>{labels[v["arm"]]} · {flag(v["ok"])} · 稿 {v["j"]}<p>{h(v["text"])}</p><small>{h(v["reason"])}</small></article>')
            parts.append('</section></details>')
    parts.append('</html>')
    f=o/'逐题核对.html';f.write_text(''.join(parts),encoding='utf8')
    raw=f.read_text(encoding='utf8')
    assert raw.count('<article>')==97 and all(h(v['text']) in raw for v in z)
    write(o/'passed.json',dict(sha=digest(f),n=len(z)))
if __name__=='__main__':render(Path(sys.argv[1]))
