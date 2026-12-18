"""Self-contained Chinese paired transcript explorer."""
from .score import *
from html import escape as h
LABEL=dict(base='训练前',ce='正句 CE',pool='合并单次',static='冻结档案',live='只调权重',once='第二轮换稿后固定',refresh='连续换稿')
CSS="""*{box-sizing:border-box}body{margin:0 auto;max-width:1120px;padding:24px;font:16px/1.72 system-ui,sans-serif;color:#1b333d;background:#f7f7f2}
section{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr))}
h1,h2,h3{line-height:1.32}h1{font-size:clamp(26px,4vw,38px)}h2{margin-top:32px}p{white-space:pre-wrap;overflow-wrap:anywhere}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;min-width:660px;width:100%;background:#fff}
th,td{padding:8px 12px;text-align:right;border-bottom:1px solid #dbe0dc}th:first-child,td:first-child{text-align:left}
small{color:#47616b}a{color:#075b77;text-decoration:none}summary{cursor:pointer;font-weight:650}nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}
nav a,select{background:#fff;border:1px solid #b6c8c6;border-radius:6px;padding:4px 12px;font:inherit;color:#21414b}
details,article{padding:12px 16px;margin:12px 0;background:#fff;border:1px solid #d2ded9;border-radius:10px}
summary:hover,a:hover{background:#e0eeeb}article{margin:0}b,.pass{color:#056353}.loss,strong{color:#ab3516}
.wide{overflow-x:auto}div.note,tr:last-child{background:#e2f2ed}div.note{padding:12px 16px;margin:12px 0;border-radius:8px}
header{background:#f7f7f2;position:sticky;top:0;border-bottom:1px solid #b7c8c4;padding:10px 0;z-index:1}details[id],h2[id]{scroll-margin-top:95px}
mark{background:#ffebcc}small,p{word-break:break-word}select{max-width:65vw}"""
def run(o):
    b=o.parent;o.mkdir()
    result=read(b/'score01/results.json')
    f=b/'score01/items.jsonl';assert digest(f)==result['hashes'][1]
    by={(t['typ'],t['i'],t['arm']):t for t in rows(f)}
    first=rows(b/'fit01/result/base_round1.jsonl')
    timeline=rows(b/'review01/timeline.jsonl')
    branches={x['i']:x for x in rows(b/'branches01/cases.jsonl')}
    out=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LongTutor 逐轮更新错稿</title><style>'+CSS+'</style><body id="top">',
         '<small>LONGTUTOR　/　7B　·　训练 8 人　·　开发 24 ＋ 15 人</small><h1>导师从最新的错误里学到了什么？</h1>',
         '<p>点击学生编号查看同一输入下的原稿与判定。＋ 表示连续换稿组独有的通过，− 表示只有对照组通过。开发与训练分开计数。单人核对，未调用官方裁判。</p>',
         '<header>对照　<select id="arm">'+''.join(f'<option value="{k}">{LABEL[k]}</option>' for k in ['static','once','pool','base','live','ce'])+'</select>　<a href="#top">页首 ↑</a></header>',
         '<nav><a href="#dev">原开发集</a><a href="#extra">新增开发集</a><a href="#train">三轮训练原稿</a><a href="#train404">404 号</a></nav>',
         '<small>O 合格　O+ 有具体联系　H 历史错　A 无据归因　M 当前题错　D 代答　U 未推进　X 缺可核引用　? 存疑。各类错误可以重叠。</small>']
    for typ,heading in [('dev','原开发集'),('extra','新增开发集'),('train','训练者')]:
        r=result['panels'][typ];panel=rows(b/'fit01_in'/(typ+'.jsonl'))
        out.append(f'<h2 id="{typ}">{heading} · {len(panel)} 人</h2><div class="wide"><table><tr><th>组别</th><th>合格</th><th>具体联系</th><th>当前题错</th><th>历史错</th><th>无据归因</th></tr>')
        for k,v in r.items():
            out.append(f'<tr><td>{LABEL[k]}</td>'+''.join(f'<td>{v[a]}</td>' for a in ['ok','use','math','history','assume'])+'</tr>')
        out.append('</table></div><nav>')
        for t in panel:
            i=t['i'];passed=','.join(k for k in r if by[typ,i,k]['ok'])
            out.append(f'<a href="#{typ}{i}" data-num="{i}" data-ok="{passed}" data-typ="{typ}">{i}</a>')
        out.append('</nav>')
        for u,t in enumerate(panel):
            i=t['i'];key=typ+str(i)
            out.append(f'<details id="{key}"><summary>{i} 号　·　当前题 {facts(t)[0]}</summary><p>{h(elements(t)[0])}</p>')
            out.append('<details><summary>原始公开输入</summary>'+''.join('<p>'+h(x['content'])+'</p>' for x in t['public'])+'</details>')
            if typ=='train':
                if i in branches:
                    x=branches[i]
                    out.append('<h3>导师从哪一个词开始说得不同？</h3>')
                    out.append(f'<small>两稿共同的开头</small><p>{h(x["condition"])}</p><section>')
                    for key,title,flag in [('good','原始正稿的后续','direct_pos'),('bad','新错稿的后续','direct_neg')]:
                        tail=x[key+'_tail'];word=x[key]
                        assert tail.startswith(word)
                        label='首个词元在本段监督中' if x[flag] else '首个词元未在本段直接监督'
                        out.append(f'<div class="note">{title}<p><mark>{h(word)}</mark>{h(tail[len(word):])}…</p><small>{label}</small></div>')
                    out.append('</section><small>高亮处是首次文字分歧。两份回复的来源提示可能不同，首次分歧本身未必是错误。</small>')
                out.append('<h3>三次训练前的观察稿</h3>')
                assert first[u]['id']==t['id']
                out.append('<div class="note">第 1 轮<p>'+h(first[u]['content'])+'</p></div>')
                for x in timeline:
                    if x['i']!=i:continue
                    out.append(f'<div class="note">第 {x["r"]} 轮<p>{h(x["text"])}</p><small>{h(x["notes"])}</small>')
                    if x['slot']:out.append('<p>原负段　'+h(x['previous'])+'<br>新负段　<mark>'+h(x['now'])+'</mark></p>')
                    out.append('</div>')
            out.append('<section>')
            for arm in ['refresh','static','once','pool','base','live','ce']:
                if arm not in r:continue
                x=by[typ,i,arm];tag='b' if x['ok'] else 'strong'
                ann='　触顶' if x['limit'] else ''
                out.append(f'<article data-arm="{arm}" data-typ="{typ}">{LABEL[arm]}　<{tag}>{x["code"]}</{tag}>　<small>稿 {x["j"]}{ann}</small><p>{h(x["text"])}</p><small>{h(x["reason"])}</small></article>')
            out.append(f'</section><a href="#{typ}">返回本组 ↑</a></details>')
    out.append("""<script>
const select=document.querySelector("#arm");
function apply(){
 document.querySelectorAll('article').forEach(el=>{el.hidden=el.dataset.typ!=='train' && ![select.value,'refresh'].includes(el.dataset.arm)});
 document.querySelectorAll('[data-num]').forEach(a=>{
  const set=a.dataset.ok.split(','),k=a.dataset.typ==='train'?'once':select.value;
  const delta=Number(set.includes('refresh'))-Number(set.includes(k));
  a.textContent=(delta>0?'＋':delta<0?'−':'')+a.dataset.num;
  a.className=delta>0?'pass':delta<0?'loss':'';
 });
}
function jump(){let el=document.getElementById(location.hash.slice(1));if(el&&el.tagName==='DETAILS'){el.open=true;el.scrollIntoView()}}
document.querySelectorAll('[data-num]').forEach(a=>a.addEventListener('click',()=>{document.getElementById(a.hash.slice(1)).open=true}));
select.addEventListener('change',apply);window.addEventListener('hashchange',jump);apply();jump();
</script></body></html>""")
    text=''.join(out);path=o/'逐人核对.html'
    assert text.count('<article ')==len(by)==289 and text.count('原始公开输入')==47
    assert all(h(x['text']) in text for x in by.values())
    assert all(('id="'+a+'"') in text for a in re.findall('href="#([^"]+)"',text))
    path.write_text(text,encoding='utf8')
    write(o/'receipt.json',dict(sha=digest(path),n=len(by),scored=result['hashes'][1]))
if __name__=='__main__':run(Path(sys.argv[1]))
