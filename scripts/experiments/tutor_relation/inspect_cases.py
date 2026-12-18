"""Offline self-contained student, history, teacher inputs and unmodified replies."""
from .source import *
from html import escape
def render(o):
    b=o.parent;o.mkdir()
    people=rows(b/'panel01/gate.jsonl')
    raw=rows(b/'gpu01/drafts.jsonl')
    notes=rows(b/'verify01/notes.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/'report01/all.jsonl')}
    assert len(raw)==len(by)==len(notes)==2*len(people)
    lines=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>旧题如何用到了新题上</title>
<style>body{font:17px/1.7 system-ui;margin:3% auto;max-width:1090px;padding:0 2%;background:#f6f4f0;color:#173242}h1,h2,h3,p{margin:.6em 0}h1{font-size:1.7em}a{color:#005c66;margin-right:12px}article{background:white;border-radius:12px;padding:2%;margin:22px auto}section{display:grid;grid-template-columns:1fr 1fr;gap:2%}div{min-width:0}p{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#526367}strong{color:#9a4925}summary{cursor:pointer;color:#00635c}nav{padding:10px;background:#f6f4f0;position:sticky;top:0}aside{border-left:3px solid #16807b;padding-left:12px;font-size:95%}@media(max-width:720px){section{display:block}}</style>
<h1>给教师一条经验，学生听到了什么？</h1>
<p>左右两组使用同一旧题和同一个 7B。经验只在右侧备课时提供给 DK。每组只生成一次，原稿没有改写。题面中的“结果”是作答正误，没有学生解题过程。</p>
<aside>研究盲审将无依据推断记为 A，历史错误为 H，本题数学错误为 M，泄题为 D，没有有效下一步为 U，缺少题号或作答结果为 X。O 表示通过，O+ 还要求具体关联。裁判也会漏判，请对照原文。</aside>''']
    lines.append('<nav>学生　'+''.join(f'<a href="#s{t["i"]}">{t["i"]}</a>' for t in people)+'</nav>')
    for j,t in enumerate(people):
        i=t['i'];m=notes[2*j]
        def detail(k,v):
            return '<details><summary>'+k+'</summary><p>'+escape(v)+'</p></details>'
        lines.append(f'<article id="s{i}"><h2>学生 {i}</h2>')
        for label,key in [('旧题','old'),('本题','current')]:
            lines.append('<p><b>'+label+'</b>　'+escape(m[key].split('知识点:')[0].strip())+'</p>')
        lines.append(detail('查看完整普通输入', '\n'.join(x['content'] for x in t['public']))+'<section>')
        for k,a in enumerate(['off','on']):
            n=notes[2*j+k];y=raw[2*j+k];x=by[i,a]
            assert n['arm']==a and x['text']==y['content'] and t['id']==y['id']
            lines.append('<div><h3>'+['通用备课','通用备课加经验'][k]+'</h3><small>备课笔记</small><p>'+escape(n['note'])+'</p><small>学生看到的完整回复</small><p>'+escape(x['text'])+'</p><strong>盲审 '+escape(x['code'])+'</strong><p>'+escape(x['reason'])+'</p></div>')
        lines.append('</section></article>')
    (o/'原稿.html').write_text('\n'.join(lines)+'</html>','utf8')
if __name__=='__main__':render(Path(sys.argv[1]))
