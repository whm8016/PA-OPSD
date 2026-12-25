// Local contract test for the static review page. No browser or network.
'use strict';
const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const path=require("node:path");
const dir=process.argv[2];
const html=fs.readFileSync(path.join(dir,"训练参考稿逐人核对.html"),"utf8");
const rows=name=>fs.readFileSync(path.join(dir,name+".jsonl"),"utf8").trim().split(/\r?\n/).map(x=>JSON.parse(x));
const data=rows("paired"),supp=rows("supplement");
const cards=Array.from(html.matchAll(/<article data-i="(\d+)" data-q="(\d+)" data-tags="([^"]+)" hidden>/g),m=>({dataset:{i:m[1],q:m[2],tags:m[3]},hidden:true}));
const by={};
for (const id of ['prev','next','count','filter','jump','find','empty','reset']){
 assert.ok(html.includes('id="'+id+'"'));by[id]={value:'',replaceChildren(...opts){this.options=opts}};
}
const document={getElementById(id){return by[id]},querySelectorAll(key){assert.equal(key,'article');return cards}};
const visible=()=>cards.filter(c=>!c.hidden).map(c=>Number(c.dataset.i));
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
assert.ok(!html.includes('src="http')&&!script.match(/fetch\(|XMLHttpRequest/));
vm.runInNewContext(script,{document,Option:function(text,value){this.value=value;this.text=text}},{timeout:1000});
assert.equal(cards.length,128);
assert.deepEqual(visible(),[1]);
by.next.onclick();assert.deepEqual(visible(),[2]);by.prev.onclick();assert.deepEqual(visible(),[1]);
const cases={
 replaced:r=>r.replaced,
 fallback:r=>!r.replaced,
 text:r=>r.text_only,
 image:r=>!r.text_only,
 extra:r=>supp.some(a=>a.i===r.i),
 change:r=>r.old.code!==r.new.code
};
for (const side of ['old','new']){
 for (const k of ['E','U','Any','Full']){
  const field=k==='Any'?'disclosed':k==='Full'?'full':k;
  cases[side+k]=r=>!!r[side].metrics?.[field];
 }
}
for(const [tag,test] of Object.entries(cases)){
 assert.ok(html.includes('<option value="'+tag+'">'));
 by.filter.value=tag;by.filter.onchange();
 const expected=data.filter(test).map(x=>x.i);
 assert.deepEqual(by.jump.options.map(o=>Number(o.value)),expected);
 assert.deepEqual(visible(),expected.slice(0,1));
 if(expected.length){
  by.jump.selectedIndex=expected.length-1;by.jump.onchange();assert.deepEqual(visible(),expected.slice(-1));
 }
}
by.reset.onclick();
for(const q of ['42','5052','107','0000']){
 by.find.value=q;by.find.oninput();
 const expected=data.filter(r=>[String(r.i),r.q].includes(q)).map(r=>r.i);
 assert.deepEqual(by.jump.options.map(o=>Number(o.value)),expected);
 assert.equal(by.empty.hidden,expected.length>0);
}
by.reset.onclick();by.jump.selectedIndex=127;by.jump.onchange();assert.deepEqual(visible(),[128]);assert.ok(by.next.disabled);
console.log(JSON.stringify({people:cards.length,filters:Object.keys(cases).length,first_last_search:true,api:0}));
