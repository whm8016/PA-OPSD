"""Offline side-by-side comparison of untouched 7B outputs, with all labels shown."""
from .paths import *
from html import escape
def run(o):
    o.mkdir()
    b=o.parent
    data=rows(b/'impact02/labeled.jsonl')
    students=rows(b/'source01/people.jsonl')
    short=rows(b/'audit_short01/generated.jsonl')
    options=[]
    chunks=[]
    names={'parent':'同批父代','short_full':'一步 · 完整','short_omit149':'一步 · 取消 149','full':'两步 · 完整'}
    names.update({'omit'+str(i):'两步 · 取消 '+str(i) for i in read(b/'drop01_in/manifest.json')['arms'][1:]})
    labels={'ok':'未见明确错误','unclear':'存疑','M':'数学或题意错误','A':'无依据的归因','AM':'归因与数学错误','short':'短批观察'}
    total=0
    for t in students:
        i=t['i']
        cur,info,_=split(t)
        options.append(f'<option value="s{i}">{i} 号　题 {t["current"]}</option>')
        chunks.append(f'<section id="s{i}" {"hidden" if i!=110 else ""}><div class="intro"><strong>{i} 号的当前题</strong><pre>{escape(cur)}</pre>')
        chunks.append('<details><summary>查看输入中的历史与统计</summary><pre>'+escape(json.dumps(info,ensure_ascii=False,indent=2).replace('\\n','\n'))+'</pre></details></div>')
        records={v['name']:v for v in data if v['i']==i}
        records.update({'short_'+v['name']:dict(**v,code='short',note='不计入两步对照') for v in short if v['i']==i})
        chunks.append('<div class="grid">')
        for n,name in names.items():
            if n not in records:
                assert n.startswith('short_')
                continue
            total+=1
            v=records[n]
            limit=' · 达到长度上限' if v['limit'] else ''
            code=v['code']
            chunks.append(f'<article><h2>{name}</h2><pre>{escape(v["text"])}</pre><footer class="{code}">{labels[code]}{limit}　{escape(v["note"])}</footer></article>')
        chunks.append('</div></section>')
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一道题，去掉一份训练后导师怎样讲</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1180px;padding:30px;background:#f3f5f7;color:#1e3240;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}
h1{font-size:clamp(23px,4vw,32px);line-height:1.3;margin:8px 0}nav{position:sticky;top:0;background:#153447;color:#fff;padding:10px 16px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;border-radius:8px}
select,button{font:inherit;border:0;padding:3px 10px;border-radius:4px;color:#122f42;background:#f7fafc;cursor:pointer}button{background:#d6eeeb}
pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0}summary{color:#126454;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}article,.intro{background:white;padding:18px 22px;border:1px solid #dae2e8;border-radius:10px;display:flex;flex-direction:column}
.intro{margin:15px 0}h2{font-size:17px;margin:0;color:#184767}footer{font-size:14px;color:#983b1e;border-top:1px solid #d8e0e5;padding-top:10px;margin-top:auto}.ok{color:#086951}.short,.unclear{color:#596678}
@media(max-width:600px){body{padding:12px}nav{gap:6px}article,.intro{padding:14px}}</style>
<small>LongTutor　/　7B　/　训练池复核　·　2026.12.16</small>
<h1>同一道题，去掉一份训练后导师怎样讲</h1>
<p>取消某人时仍让他参与前向，只把他的损失置零。先看 110 号，留意总数是 32 还是 28。短批只覆盖前 16 人。下方是普通输入下的原稿与本地复核，未见明确错误并不表示整篇教学合格。</p>
<nav><label for="who">学生</label><select id="who">""" + ''.join(options) + """</select><button onclick="move(-1)">上一位</button><button onclick="move(1)">下一位</button><span id="position"></span></nav>""" + ''.join(chunks) + """
<script>
const who=document.getElementById('who')
function change(){document.querySelectorAll('section').forEach(el=>el.hidden=el.id!==who.value)
document.getElementById('position').textContent=(who.selectedIndex+1)+' / '+who.length;location.hash=who.value;window.scrollTo(0,0)}
function move(k){who.selectedIndex=(who.selectedIndex+k+who.length)%who.length;change()}
who.onchange=change
if([...who.options].some(o=>o.value===location.hash.slice(1)))who.value=location.hash.slice(1)
change()
</script></html>"""
    assert total==372 and len(students)==34 and page.count('<article>')==total
    f=o/'逐人原稿.html'
    f.write_text(page,'utf8',newline='\n')
    print(total,digest(f))
if __name__=='__main__':run(Path(sys.argv[1]))
