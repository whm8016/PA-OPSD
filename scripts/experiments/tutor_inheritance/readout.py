"""Small local evidence pages. Show all nine real updates, no deploy-time postprocessing."""
from .policy import *
from html import escape
def run(o):
    o.mkdir()
    b=o.parent
    cfg,data=load(b/'panel01','label')
    allrows=rows(PREV/'impact02/labeled.jsonl')
    by={(v['i'],v['name']):v for v in allrows}
    people={t['i']:t for t in rows(PREV/'source01/people.jsonl')}
    arms=list(cfg['checks'])
    title={'parent':'父代','full':'完整',**{a:'去 '+a[4:] for a in arms[2:]}}
    colors={'ok':'#d0efe0','A':'#ffdfb8','M':'#f6ced0','AM':'#ecbfdf','unclear':'#e6ebf2'}
    labels={'ok':'通过','A':'归因','M':'数学','AM':'两者','unclear':'存疑'}
    scores={};html=[]
    html.append("""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>九次更新影响了谁</title><style>
body{font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;margin:32px auto;color:#1f3240;width:min(1160px,94%)}h1{font-size:clamp(23px,3vw,32px);margin:6px 0}
h2{font-size:20px}small{color:#5d6877}div{overflow-x:auto}table{width:100%;min-width:810px;border-spacing:3px;font-size:15px}
th,td{text-align:center;padding:3px 5px;border-radius:3px}thead{background:#14374b;color:#fff}
tbody tr:nth-child(even){background:#f1f4f7}a{color:#154a66}summary{cursor:pointer}details{margin:10px 0;background:#f3f6f8;border-radius:7px;padding:10px 18px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;margin:4px auto 18px}article{padding:12px 0;border-bottom:1px solid #d5dfe9}
button{border:none;color:#14374b;padding:7px;font:inherit;cursor:pointer}b{font-weight:600}footer{margin-top:32px}</style>
<small>LongTutor　/　真实训练记录　/　2026.12.16</small>
<h1>九次更新影响了谁？</h1>
<p>每列是整个 7B 导师。每一列都从同一起点更新两步，“去”表示保留某位学生的前向，但不给他的样本计算梯度。左侧父代没有更新。点击表格任意一格看对应的原稿。</p>
<p>“通过”指没有发现明确无据归因或数学错误。存疑单列。这里是训练池的 18 人，不能按官方教学质量解释。所有候选中仅 150、56、126 号会改变通过状态。</p>
<div><table><thead><tr><th>学生</th><th>题号</th>""")
    html.extend('<th>'+title[k]+'</th>' for k in arms);html.append('</tr></thead><tbody>')
    body=[];coverage=Counter()
    for qid,students in data.items():
        for i,v in students.items():
            tags=set(v[k]=='ok' for k in arms[1:])
            state='vary' if len(tags)>1 else 'always' if True in tags else 'never'
            persist=all('A' in v[k] for k in arms[1:])
            coverage[state]+=1;coverage['always_A']+=persist
            add(o/'per_person.jsonl',dict(i=i,q=qid,state=state,persist=persist,codes=v))
            html.append(f'<tr><th>{i}</th><td>{qid}</td>')
            body.append(f'<details id="s{i}"><summary>{i} 号　题 {qid}　查看输入及各组原稿</summary><pre>'+escape(people[i]['public'][1]['content'])+'</pre>')
            for k in arms:
                r=by[i,k];c=v[k];assert r['code']==c
                html.append(f'<td style="background:{colors[c]}"><button style="background:transparent" onclick="show({i},\'{k}\')">{labels[c]}</button></td>')
                body.append(f'<article id="r{i}{k}"><b>{title[k]}　{labels[c]}　{escape(r["note"])}</b><pre>'+escape(r['text'])+'</pre><a href="#top">回到表格</a></article>')
            html.append('</tr>');body.append('</details>')
    html.append('</tbody><tfoot><tr><th>通过</th><td>/ 18</td>')
    for k in arms:
        scores[k]=sum(v[k]=='ok' for g in data.values() for v in g.values())
        html.append(f'<th>{scores[k]}</th>')
    html.append('</tr></tfoot></table></div><h2>同一学生的公开输入与十份原稿</h2>')
    html.extend(body)
    html.append("""<script>function show(i,k){document.getElementById('s'+i).open=true; document.getElementById('r'+i+k).scrollIntoView({block:'center'})}</script></html>""")
    f=o/'逐人核对.html'
    f.write_text(''.join(html).replace('<h1>','<h1 id="top">'),'utf8',newline='\n')
    from lxml import html as parser
    d=parser.parse(str(f),parser=parser.HTMLParser(encoding='utf8'))
    assert len(d.xpath('//article'))==180
    for g in data.values():
        for i in g:
            for k in arms:assert d.xpath(f'//article[@id="r{i}{k}"]/pre')[0].text_content()==by[i,k]['text']
    write(o/'report.json',dict(coverage=coverage,counts=scores,sha=digest(f),entry=digest(__file__)))
    print(coverage,scores)
if __name__=='__main__':run(Path(sys.argv[1]))
