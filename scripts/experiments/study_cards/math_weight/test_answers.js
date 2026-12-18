const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const src=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0];
const records=fs.readFileSync(process.argv[3],'utf8').trim().split('\n').map(JSON.parse);
const ui={};
function Option(text,value){this.text=text;this.value=String(value);}
const ctx=vm.createContext({Option,document:{getElementById(id){
 return ui[id]??={replaceChildren(...args){this.opts=args;this.value=args[0].value;},
 querySelector(k){return this[k]??={}}};
}}});
vm.runInContext(src,ctx);
const scores=fs.readFileSync(process.argv[4],'utf8').trim().split('\n').map(JSON.parse);
let total=0,all=0;
for(const f of ui.filter.opts){
 ui.filter.value=f.value;ui.filter.onchange();
 ui.prev.onclick();assert.equal(ui.person.value,ui.person.opts.at(-1).value);
 ui.next.onclick();assert.equal(ui.person.value,'0');
 if(f.value==='0')assert.equal(ui.person.opts.length,140);
 if(f.value==='4')assert.equal(ui.person.opts.length,7);
 if(f.value==='5')assert.equal(ui.person.opts.length,18);
 if(f.value==='6')assert.equal(ui.person.opts.length,14);
 for(const p of ui.person.opts){
  ui.person.value=p.value;ui.person.onchange();
  const j=+p.text.split(' ')[1]-1;
  const r=records[j],s=scores[j];
  assert.equal(r.id,s.id);
  for(const k of ['equal','math','parent']){
   const v=s.scores[k==='parent'?'uniform':k];
   const mean=v?['history','strategy','coherence','comprehension'].reduce((x,y)=>x+v[y+'_score'],0)/4:null;
   assert.equal(ui[k].pre.textContent,r[k].text);
   assert.ok(ui[k].innerHTML.includes('<span>'+(v?mean.toFixed(2):'缺分')+'</span>'));
   if(f.value==='0')all++;
   total++;
  }
 }
}
assert.equal(all,420);console.log({all,total});
