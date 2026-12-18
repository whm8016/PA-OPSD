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
assert.equal(ui.problem.textContent,records[46].current);
assert.match(ui.side1.innerHTML,/166\.\d+ 天|167\.\d+ 天/);
let count=0,all=0;
for(const v of ui.pair.opts){
 ui.pair.value=v.value;ui.pair.onchange();
 const pair=vm.runInContext('pair',ctx);
 for(const f of ui.filter.opts){
  ui.filter.value=f.value;ui.filter.onchange();
  ui.prev.onclick();assert.equal(ui.person.value,ui.person.opts.at(-1).value);
  ui.next.onclick();assert.equal(ui.person.value,'0');
  if(f.value==='3')assert.equal(ui.person.opts.length,140);
  for(const p of ui.person.opts){
   ui.person.value=p.value;ui.person.onchange();
   const t=records[+p.text.split(' ')[1]-1];
   assert.equal(ui.problem.textContent,t.current);
   pair.forEach((k,i)=>{
     const node=ui['side'+i];
     assert.equal(node['.answer'].textContent,t[k].text);
     if(t[k].latest.length)assert.equal(node['.history'].textContent,t[k].latest.join('\n\n'));
     assert.equal(node.innerHTML.includes('s out'),t[k].stale);
     count++;if(f.value==='3')all++;
   });
  }
 }
}
assert.equal(all,1680);
console.log({count,all});
