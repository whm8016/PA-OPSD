"""Self-contained review of 86 paired originals with fixed labels."""
from .freeze import *
from html import escape

def run(out):
    out.mkdir()
    source=BASE/'diff01'
    check(source)
    tags=read(source/'labels.jsonl')
    rows=read(source/'pairs.jsonl')
    orig=read(PACK/'public.jsonl')
    outputs=[read(REV.parent/'formal'/(a+'.jsonl')) for a in ['fixed','live']]
    parts=[]
    labels={'E':'数学错误','P':'可执行','U':'存疑','PD':'可执行，给出答案','=':'相同，未重判'}
    for r in rows:
        j=r['i']-1
        x=orig[j]
        text=x['public'][1]['content'].split('知识点:')[0].split('\n',2)[-1].replace('$$','')
        replies=[z[j]['content'] for z in outputs]
        assert all(z[j]['id']==x['id'] for z in outputs)
        assert (replies[0]==replies[1])==(r['idx'] is None)
        a,b=r['tags']
        mode='same' if a=='=' else 'equal' if a==b else 'improve' if a=='E' else 'worse' if b=='E' else 'other'
        h=f'<article data-k="{mode}" data-id="{j+1}" data-q="{r["q"]}"><header>第 {j+1} 人　·　题号 {r["q"]}</header><h3>{escape(text)}</h3><section>'
        for k,name in enumerate(['固定选错','动态选错']):
            reason='同一学生两组正文相同，对配对差贡献为零。'
            if a!='=':
                lab=tags[r['idx'][k]]
                assert lab['text']==replies[k] and lab['tag']==r['tags'][k]
                reason=lab['reason']
            c=r['tags'][k]
            h+=f'<div><b>{name}</b> <em class="{c}">{labels[c]}</em><p>{escape(replies[k])}</p><aside>{escape(reason)}</aside></div>'
        parts.append(h+'</section></article>')
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>逐题核对 · 固定与动态</title>
<style>body{margin:auto;color:#162a3c;background:#f3f4f2;max-width:1090px;padding:26px 4%;font:16px/1.65 "Microsoft YaHei",sans-serif}h1{font-size:clamp(24px,4vw,36px);margin:4px 0}header{color:#416376;font-size:14px}h3,p{white-space:pre-wrap;overflow-wrap:anywhere;font-size:16px}h3{margin:8px 0 20px}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px}article{background:white;padding:20px 24px;border-radius:9px;margin:18px 0}em{font-style:normal;padding:4px 9px;background:#e7edf0;font-size:14px;border-radius:4px}.P{background:#d5efe6;color:#035c4b}.E{background:#fbe2d8;color:#953510}aside{font-size:14px;color:#425867;border-top:1px solid #c6d1d8;padding-top:10px}nav{position:sticky;top:0;background:#f3f4f2;padding:10px 0}select,input{max-width:46%;padding:8px;font:inherit;border:1px solid #69808c;border-radius:4px;box-sizing:border-box}output{font-weight:bold;margin:8px} @media(max-width:730px){section{grid-template-columns:1fr}article{padding:14px}output{display:block}}</style>
<header>LongTutor　/　7B 训练复核　/　开发集无图题</header><h1>动态选错后，哪几份讲解真的改对了？</h1>
<p>86 人中，动态组有 3 人不再出现明确数学错误，另有 3 人新增错误。45 人两组同文，41 人不同。下方先列出判定变化的 8 人。判读只核对当前题的数学内容，保留末尾残句和重复。Codex 单人复查，无法由此给出两组完整错误率或 Content。</p>
<nav><select id="filter" aria-label="比较范围"><option value="change">判定变化</option><option value="improve">不再明确错</option><option value="worse">新增明确错</option><option value="text">正文不同</option><option value="same">正文相同</option><option value="all">全部</option></select> <input id="search" placeholder="题号或 #序号" aria-label="按题号或学生序号搜索"><output></output></nav>
<main>"""+''.join(parts)+"""</main><script>
const sel=document.querySelector('select'),input=document.querySelector('input'),items=[...document.querySelectorAll('article')];
function show(){let n=0,q=input.value.trim();for(const el of items){let k=el.dataset.k,f=sel.value;let ok=f==='all'||f===k||f==='change'&&!['same','equal'].includes(k)||f==='text'&&k!=='same';if(q)ok=q==='#'+el.dataset.id||q===el.dataset.q;el.hidden=!ok;if(ok)n++}document.querySelector('output').textContent=n+' / 86 人'}
sel.onchange=()=>{input.value='';show()};input.oninput=show;show();
</script></html>"""
    (out/'数学复核.html').write_text(page,'utf8')
    lock(out,dict(view=sha(Path(__file__)),labels=sha(source/'lock.json')))
if __name__=='__main__':run(BASE/sys.argv[1])
