const vm=require('node:vm'),assert=require('node:assert/strict'),fs=require('node:fs');
const src=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0];
const ui={};
function Option(text,value){this.text=text;this.value=String(value)}
const run=new vm.Script(src);
run.runInNewContext({Option,document:{getElementById(id){
 return ui[id]??={replaceChildren(...args){this.opts=args;this.value=args[0].value}};
}}});
assert.match(ui.r.textContent,/去减 62/);
ui.win.onclick();assert.match(ui.l.textContent,/已知的15/);
let draws=0;
for(const k of ['loss','six']){
 ui[k].onclick();assert.equal(ui.person.opts.length,k==='loss'?86:140);
 for(const p of ui.person.opts)for(const r of ui.rule.opts){
  ui.person.value=p.value;ui.rule.value=r.value;
  for(const s of ui.seed.opts){
   ui.seed.value=s.value;ui.rule.onchange();draws++;
   assert.ok(ui.hist.textContent&&ui.le.textContent&&ui.re.textContent&&ui.q.textContent);
   if(ui.seed.disabled)break;
  }
 }
}
console.log(draws,'passed');
