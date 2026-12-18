"""Entirely local, no requests, no scores from the display layer."""
from .score import *
import html
def esc(text):return html.escape(str(text))
def run(out,score,blind):
    out.mkdir()
    root=out.parent
    data=defaultdict(dict)
    for t in rows(root/score/'per_item.jsonl'):data[(t['panel'],t['i'])][t['arm']]=t
    review=rows(root/blind/'review.jsonl')
    tags=['父代','逐轮找错','冻结找错','单次打乱','动态稿回放']
    body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LongTutor｜同一个学生，五份原稿</title><style>
body{margin:auto;padding:24px;max-width:1220px;color:#102c37;background:#f6f7f4;font:16px/1.65 "Microsoft Yahei",sans-serif}
nav{background:#f6f7f4;position:sticky;top:0;padding:10px 0;border-bottom:1px solid #d4dbda}
button,input{font:inherit;border:1px solid #94aaa9;padding:5px 10px;margin:4px;border-radius:5px;background:white}
button{cursor:pointer}button.on{background:#144f52;color:white}
summary{cursor:pointer;font-weight:bold}details{margin:14px 0;background:white;padding:16px;border-radius:7px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px}
article{padding:13px;background:#fbf0e8;border-top:3px solid #c47343}
article.good{background:#e4f4f0;border-color:#167b6c}
p,aside{white-space:pre-wrap;overflow-wrap:anywhere}aside{color:#475a69;font-size:14px}small{color:#52636b}
</style><h1>同一个学生，五份原稿</h1>
<p>同题确认 17 人和开发逐稿复核 62 人。编号只在各自划分内有效。绿色表示历史首句正确、有数学推进且未发现错误、无据归因或代答。点开展开原稿和核对理由。所有文字都来自留档，未对回复进行改写。</p>
<nav><button class="on" data-f="all">全部</button><button data-f="dev">开发</button><button data-f="train">同题确认</button><button data-f="win">相对冻结改好</button><button data-f="loss">相对冻结改坏</button><input placeholder="学生编号或题号" size=15><span id="total"></span></nav>''']
    for (panel,i),items in sorted(data.items()):
        assert set(items)==set(ARMS)
        x=items['live'];card=review[x['j']-1];hist=[]
        for t in items.values():
            c=review[t['j']-1]
            assert c['i']==i and c['panel']==panel and c['key']==t['key']
            hist.extend(c['hist'])
        verdict='win' if x['joint']>items['frozen']['joint'] else 'loss' if x['joint']<items['frozen']['joint'] else 'tie'
        flags='　'.join(k+(' ✓' if items[a]['joint'] else ' ×') for k,a in zip(tags,ARMS))
        name=('开发' if panel=='dev' else '同题确认')+' '+str(i)+'　题 '+x['q']
        body.append(f'<details data-t="all {panel} {verdict}" data-num="{i} {x["q"]}"><summary>{esc(name)}　　 <small>{esc(flags)}</small></summary><p>{esc(card["cur"])}</p>')
        body.append('<aside>'+esc('\n\n'.join(dict.fromkeys(hist)))+'</aside><section>')
        for a,name in zip(ARMS,tags):
            t=items[a];c=review[t['j']-1]
            css='good' if t['joint'] else 'fail'
            msg='通过' if t['joint'] else '未过'
            if not t['first']:msg+='，首句未通过'
            if t['limit']:msg+='，达到长度上限'
            body.append(f'<article class="{css}"><b>{name}　{msg}</b><p>{esc(c["text"])}</p><small>原稿 {t["j"]}　{esc(t["note"])}</small></article>')
        body.append('</section></details>')
    body.append('''<script>
let mode='all';const q=document.querySelector('input');
function apply(){let n=0;for(let el of document.querySelectorAll('details')){el.hidden=!(el.dataset.t.split(' ').includes(mode)&&(!q.value.trim()||el.dataset.num.split(' ').includes(q.value.trim())));n+=!el.hidden}
document.querySelector('#total').textContent=n+' 人'}
q.oninput=apply;for(let btn of document.querySelectorAll('button'))btn.onclick=()=>{mode=btn.dataset.f;document.querySelector('.on').classList.remove('on');btn.classList.add('on');apply()};apply()
</script></html>''')
    assert len(data)==79
    (out/'五组原稿.html').write_text(''.join(body),'utf8')
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
