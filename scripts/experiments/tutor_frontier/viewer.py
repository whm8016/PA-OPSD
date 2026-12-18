"""An offline, fixed-example visual explanation. Classifier outputs come from saved logits."""
import json, sys
from pathlib import Path
from .prepare import read
from .task import contrast,calc


def build(p):
    run=p/"retain04"
    receipt=read(run/"result/receipt.json")["models"]
    z=read(run/"bridge_check.json")
    labels=read(p/"bridge_keys.json")
    data=[]
    for i,(x,y) in enumerate(zip(labels[::2],labels[1::2],strict=True)):
        examples=[]
        for v in contrast(x,x["wrong"]):
            text=str(v["a"])+v["sym"]+str(v["b"])+" = "+str(v["rhs"])
            arith=calc(v["a"],v["sym"],v["b"])==v["rhs"]
            examples.append([text.replace("*"," × ").replace("/"," ÷ ").replace("+"," + ").replace("-"," − "),arith])
        info={}
        for name in ["start",*receipt]:
            key="start" if name=="start" else receipt[name]["source"]
            for suff in ["","_mask"]:
                logits=z["raw"][key+suff]["logits"][2*i:2*i+2]
                info[name+suff]=[logits[0],logits[1][2:]+logits[1][:2]]
        data.append(dict(id=x["index"],stem=x["q"].replace("$$",""),goals=[x["goal"],y["goal"]],examples=examples,info=info))
    cards=read(p/"cards01/dev.json")
    items=read(p/"cards01/items.json")
    texts={"start":read(p.parent/"tutor_loop_20261215_r1/read04/result/skill_transfer.json")}
    for n,v in receipt.items():
        texts[n]=read(run/"result"/(v["source"]+".json"))
    samples=[]
    for i,x in enumerate(cards):
        s={k:[v[i]["text"],v[i]["ok"]] for k,v in texts.items()}
        samples.append(dict(index=i+1,id=x["k"],stem=items[x["k"]]["stem"].replace("$$",""),
                            gold=texts["start"][i]["gold"],replies=s))
    pack=dict(data=data,samples=samples)
    target=p/"切换教学目标.html"
    with target.open("x",encoding="utf8") as a:
        a.write(TEMPLATE.replace("@DATA@",json.dumps(pack,ensure_ascii=False).replace("<","\\u003c")))
    return target


TEMPLATE = r"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>换个问题，原来的算式还对吗？</title>
<style>
*{box-sizing:border-box}body{font:16px/1.7 "Microsoft YaHei",sans-serif;margin:0;color:#173333;background:#f5f4ee}
main{max-width:1060px;margin:auto;padding:34px 5%}header,nav,.line{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
small,address,footer{font-size:14px;color:#476262;font-style:normal}h1{font-size:clamp(23px,4vw,39px);line-height:1.3;margin:14px 0 20px}h3{margin:5px 0}p{margin:8px 0}
button,select{font:inherit;border:1px solid #acbcaf;border-radius:8px;background:#fffef9;padding:6px 11px;cursor:pointer;color:inherit;max-width:100%}
button.active{background:#154e4a;color:white;border-color:#154e4a}header{justify-content:space-between}
section{background:white;border:1px solid #dddeda;border-radius:14px;margin:16px 0;padding:20px}strong{color:#11645b}
.bottom{background:#e2eee7;border-left:4px solid #3c7866;padding:15px;margin-top:15px}
.grid{display:grid;gap:15px;grid-template-columns:1fr 1fr}.grid article{padding:14px;background:#f9f8f5;border-radius:8px}
table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #e2e4df;padding:10px 6px}th{font-size:14px;color:#476262}
.bad{color:#a13921;font-weight:bold;background:#fff1e8}tr.sel{background:#eff5ef}table button{padding:3px 9px}
nav{margin-bottom:15px}.fill{flex:1}footer{padding:10px 0}.scroll{overflow:auto}
@media(max-width:680px){main{padding:17px 12px}.grid{grid-template-columns:1fr}section{padding:13px}body{font-size:15px}td,th{padding:7px 4px}table button{white-space:nowrap}table{min-width:440px}}
</style><main>
<header><strong>LongTutor　/　开发集实验</strong><small>Qwen2.5-7B　·　离线逐题记录</small></header>
<h1>换个问题，原来的算式还对吗？</h1>
<nav><button id="m0">24 道数学题</button><button id="m1">140 张学情卡</button><span class="fill"></span>
<label>训练组 <select id="arm"><option value="adaptive">动态选题</option><option value="frozen">冻结选题</option><option value="uniform">随机选题</option></select></label>
<label>种子 <select id="seed"><option>42</option><option>314</option><option>2718</option></select></label></nav>
<div id="app"></div>
<footer>教学研究演示 · 只读本地归档。24 道题的子目标和学生算式由研究者构造，模型只判断列式。140 张卡的回复由模型生成。两项均不代表官方教学四维评分。</footer>
</main>
<script>
const {data,samples}=@DATA@, el=id=>document.getElementById(id)
let mode=0,cur=data.findIndex(x=>x.id==='2190'),goal=1,idx=3,hide=false,card=0
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
function choose(arr,pos){return '<div class="line"><select id="pick">'+arr.map((x,i)=>'<option value="'+i+'" '+(i===pos?'selected':'')+'>'+(i+1)+' / '+arr.length+'　题号 '+esc(x.id)+'</option>').join('')+'</select><span class="fill"></span><button id="prev">上一条</button><button id="next">下一条</button></div>'}
function draw(){
 const key='s'+el('seed').value+'_'+el('arm').value, model=el('arm').selectedOptions[0].text
 for(let i=0;i<2;i++)el('m'+i).className=mode===i?'active':''
 let f,at,n
 if(!mode){
 const x=data[cur],s=hide?'_mask':'',baseline=x.info['start'+s][goal],z=x.info[key+s][goal],truth=i=>(i<2)!==!!goal
 const passed=(v)=>v.every((row,j)=>row.every((val,i)=>(val>0)===((i<2)!==!!j)))
 let num=id=>data.filter(x=>passed(x.info[id+s])).length
 let cell=(v,i)=>'<td class="'+((v>0)===truth(i)?'':'bad')+'">'+(v>0?'对':'错')+'</td>'
 let hint=(z[idx]>0?(x.examples[idx][1]?'这一步成立。请说明每个数表示什么，再想想下一步。':'先保留你的列式。你能换一种方法检查计算吗？'):'先说说题目现在要找什么量，再解释为什么选这个运算。')
 el('app').innerHTML=choose(data,cur)+'<div class="line" style="margin-top:14px"><small>看例子</small><button id="fixed">2190 · 追及</button><button id="hard">4209 · 相遇</button></div><section><small>原题 '+x.id+'</small><p>'+esc(x.stem)+'</p><div class="grid">'+x.goals.map((g,i)=>'<button id="g'+i+'" class="'+(goal===i?'active':'')+'">'+(i?'问题乙　':'问题甲　')+esc(g)+'</button>').join('')+'</div></section>'+
 '<section><div class="line"><strong>八次全对的题数　起点 '+num('start')+' → '+model+' '+num(key)+' / 24</strong><span class="fill"></span><label><input type="checkbox" id="hide" '+(hide?'checked':'')+'> 给模型遮住得数</label></div>'+
 '<p><small>点击算式查看追问。切换问题，算式保持不变。浅橙色表示判断错误。</small></p><div class="scroll"><table><thead><tr><th>学生写下</th><th>算术</th><th>列式标签</th><th>起点判断</th><th>'+model+'</th></tr></thead><tbody>'+
 x.examples.map(([t,a],i)=>'<tr class="'+(i===idx?'sel':'')+'"><td><button id="r'+i+'">'+esc(t)+'</button></td><td>'+(a?'对':'错')+'</td><td>'+(truth(i)?'对':'错')+'</td>'+cell(baseline[i],i)+cell(z[i],i)+'</tr>').join('')+'</tbody></table></div>'+
 '<div class="bottom"><small>模板追问示例 · 依据模型的列式判断和独立验算选择</small><br>'+hint+'</div><p><small>模型收到'+(hide?'等号左边的式子':'完整等式')+'。“对”减“错”的分数差为 '+z[idx].toFixed(3)+'，大于零判列式对。'+(truth(idx)===(z[idx]>0)?'这次分类正确。':'这次分类错误，请勿直接采用该追问。')+'</small></p></section>'
 el('fixed').onclick=()=>{cur=data.findIndex(x=>x.id==='2190');goal=1;idx=3;draw()}
 el('hard').onclick=()=>{cur=data.findIndex(x=>x.id==='4209');goal=0;idx=2;draw()}
 x.goals.forEach((_,j)=>el('g'+j).onclick=()=>{goal=j;draw()})
 x.examples.forEach((_,j)=>el('r'+j).onclick=()=>{idx=j;draw()})
 el('hide').onchange=e=>{hide=e.target.checked;draw()}
 f=j=>{cur=j;idx=goal=0};at=cur;n=data.length
 }else{
 const x=samples[card],count=id=>samples.filter(v=>v.replies[id][1]).length
 el('app').innerHTML=choose(samples,card)+'<section><small>原题 '+x.id+'</small><p>'+esc(x.stem)+'</p><strong>符合旧题引用条件的题号　'+(x.gold.length?esc(x.gold.join('、')):'无')+'</strong></section><section><div class="grid">'+['start',key].map((k,i)=>'<article><small>'+(i?model:'起点')+'　总通过 '+count(k)+' / 140</small><h3>'+(x.replies[k][1]?'规则通过':'未通过')+'</h3><p>'+esc(x.replies[k][0])+'</p></article>').join('')+'</div><p><small>卡片要求先引用有依据的旧题或从本题开始，再提问。规则检查编号、误引、漏引、问号和少数泄题形式，无法判定问题是否有教学价值。</small></p></section>'
 f=j=>card=j;at=card;n=samples.length
 }
 el('pick').onchange=e=>{f(+e.target.value);draw()}
 el('prev').onclick=()=>{f((at+n-1)%n);draw()};el('next').onclick=()=>{f((at+1)%n);draw()}
}
el('m0').onclick=()=>{mode=0;draw()};el('m1').onclick=()=>{mode=1;draw()}
el('seed').onchange=el('arm').onchange=draw;draw()
</script></html>"""


if __name__=="__main__":
    print(build(Path(sys.argv[1])))
