// Simulate each menu and compare every visible score with the exported records.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const src=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0];
const ui={};
function Option(text,value){this.text=text;this.value=String(value);}
const ctx=vm.createContext({Option,document:{getElementById(id){
 return ui[id]??={replaceChildren(...args){this.opts=args;this.value=args[0].value;}};
}}});
vm.runInContext(src,ctx);
const data=vm.runInContext('data',ctx);
assert.equal(data.length,140);
assert.equal(ui.student.opts.length,41);
let n=0;
for(const a of ui.policy.opts){
 ui.policy.value=a.value;ui.policy.onchange();
 for(const g of ui.group.opts){
  ui.group.value=g.value;ui.group.onchange();
  const all=ui.student.opts;
  if(g.value==='全部')assert.equal(all.length,140);
  ui.prev.onclick();assert.equal(ui.student.value,all.at(-1).value);
  ui.next.onclick();assert.equal(ui.student.value,all[0].value);
  for(const p of all){
   ui.student.value=p.value;ui.student.onchange();
   const r=data[Number(p.value)];
   assert.equal(ui.left.textContent,r.texts[0]);assert.equal(ui.right.textContent,r.texts[r.use[a.value]]);
   for(const b of ui.options.opts){
    ui.options.value=b.value;ui.options.onchange();n++;
    const j=Number(b.value);
    assert.equal(ui.right.textContent,r.texts[j]);
    assert.equal(ui.rightScore.textContent.includes('缺分'),r.avg[j]===null);
    const d=j===0?'0.00':r.avg[j]==null||r.avg[0]==null?'缺分，不能计算':(r.avg[j]-r.avg[0]).toFixed(2);
    assert.ok(ui.delta.textContent.endsWith(d));
   }
  }
 }
}
console.log('ok',n);
