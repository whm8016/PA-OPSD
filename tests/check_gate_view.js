const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const doc=fs.readFileSync(process.argv[2],'utf8');
const body=doc.split('<script>')[1].split('</script>')[0];
assert(!doc.includes('<iframe')&&!doc.includes('<script src='));
const el={};const ctx=vm.createContext({document:{getElementById(id){return el[id]??={}}}});
const run=s=>vm.runInContext(s,ctx);
run(body);
const all=run('payload');
assert.equal(all.length,140);
const filters=run('filters.map(([n,f])=>payload.filter(f).length)');
assert.deepEqual([...filters],process.argv[3]=='long'?[140,23,23,26,4,32,102]:[140,23,23,26,4]);
let viewed=0;
for(let j=0;j<filters.length;j++){
 el.set.value=String(j);el.set.onchange();
 for(let i=0;i<filters[j];i++){
  assert.equal(el.person.value,String(i));
  const t=run('data[+el("person").value]');
  assert(!t.id);assert(el.question.innerHTML.includes('['+t.q+']'));
  for(const mode of [0,...t.whole?[1]:[],...t.match?[2]:[],...t.factor?[3]:[]]){
   el.tabs.onclick({target:{dataset:{mode}}});
   const html=el.cards.innerHTML;assert(!html.includes('undefined')&&!html.includes('NaN'));
   assert.equal(html.split('<article>').length-1,4);
   const snippets=mode===3?['RR','RP','PR','PP'].map(k=>t.factor[k].text):['uniform','fixed','plain','paired'].flatMap(a=>mode===0?['visible2','visible7','empty2','empty7'].map(k=>t[a][k].text):mode===1?[t.whole[a].text]:[t.match[a].visible.text,t.match[a].blank.text]);
   for(const s of snippets)assert(html.includes(run('esc('+JSON.stringify(s)+')')));
   viewed++
  }
  el.next.onclick()
 }
 el.prev.onclick();assert.equal(el.person.value,String(filters[j]-1));
}
console.log(JSON.stringify({filters,viewed}))
