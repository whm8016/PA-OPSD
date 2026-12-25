// Exercise the actual in-page filter code without a browser, network or GUI.
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
const articles=Array.from(html.matchAll(/<article data-label="([^"]+)" hidden>([\s\S]*?)<\/article>/g),m=>{
  const cards=Array.from(m[2].matchAll(/class="card" data-group="([^"]+)" data-flags="([^"]*)"/g),z=>({dataset:{group:z[1],flags:z[2]}}));
  return {dataset:{label:m[1]},textContent:m[2].replace(/<[^>]+>/g,''),querySelectorAll:key=>{
    assert.equal(key,'.card');return cards;
  }};
});
const buttons=Array.from(html.matchAll(/<button data-group="([^"]+)" data-key="([^"]+)">(\d+)<\/button>/g),m=>({dataset:{group:m[1],key:m[2]},expected:Number(m[3])}));
const by={};
for(const id of ['prev','next','none','metric','search','group','jump','counter']){
  assert.ok(html.includes('id="'+id+'"'));
  by[id]={value:'',addEventListener(key,f){this[key]=f;},replaceChildren(...parts){this.count=parts.length;}};
}
assert.equal(articles.length,140);
assert.ok(buttons.length>0);
const document={querySelectorAll(key){if(key==='article')return articles;assert.equal(key,'td button');return buttons;},getElementById(id){return by[id];}};
vm.runInNewContext(script,{document,Option:function(text){this.text=text;}},{timeout:3000});
assert.equal(by.jump.count,140);
assert.equal(by.prev.disabled,true);
by.next.onclick();
assert.equal(articles[1].hidden,false);
by.prev.onclick();
assert.equal(articles[0].hidden,false);
for(const b of buttons){
  b.onclick();
  assert.equal(by.jump.count,b.expected);
  assert.equal(articles.filter(a=>!a.hidden).length,Number(b.expected>0));
}
by.group.value='';by.metric.value='';by.search.value='不可能匹配点检_d034bc';
by.search.input();
assert.equal(by.jump.count,0);assert.equal(by.none.hidden,false);
by.search.value='';by.search.input();
by.jump.selectedIndex=139;by.jump.onchange();
assert.equal(articles[139].hidden,false);assert.equal(by.next.disabled,true);
console.log(JSON.stringify({people:articles.length,buttons:buttons.length,navigation:true,empty:true,api:0}));
