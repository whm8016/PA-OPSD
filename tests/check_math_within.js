const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm');
const doc=fs.readFileSync(process.argv[2],'utf8');
assert(!doc.includes('script src=')&&!doc.includes('iframe'));
const nodes={};
const ctx=vm.createContext({document:{getElementById:id=>nodes[id]??={}}});
const run=src=>vm.runInContext(src,ctx);
run(doc.split('<script>')[1].split('</script>')[0]);
let counts=[],n=0;
for(let j=0;j<run('filters.length');j++){
 nodes.set.value=String(j);nodes.set.onchange();
 let k=run('subset.length');counts.push(k);
 for(let i=0;i<k;i++){
  const t=run('subset[+el("person").value]');
  assert.equal(nodes.person.value,String(i));
  assert(nodes.prompt.innerHTML.includes('['+t.q+']'));
  assert.equal(t.items.filter(v=>v.pick).length,1);
  for(const h of [false,true]){
   let html=nodes.examples.innerHTML;
   assert(!html.includes('undefined')&&!html.includes('NaN'));
   for(let v of t.items){
    assert(html.includes(run('esc('+JSON.stringify(v.text)+')')));
    if(!h)assert(html.includes(v.v?'四维均分 '+v.v[4].toFixed(2):'原评分缺失'));
    n++;
   }
   assert.equal(html.includes('数学模型末步'),!h);
   nodes.hide.onclick()
  }
  nodes.next.onclick()
 }
 nodes.prev.onclick();assert.equal(nodes.person.value,String(k-1))
}
assert.deepEqual(counts,[9,38,8,4,23]);
console.log(JSON.stringify({counts,n}));
