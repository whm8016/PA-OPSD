const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const src=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0];
const rows=path=>fs.readFileSync(path,'utf8').trim().split('\n').map(JSON.parse);
const dev=rows(process.argv[3]),paired=rows(process.argv[4]);
const ui={pool:{value:'strict'},person:{selectedIndex:0}};
const ctx=vm.createContext({document:{getElementById(id){return ui[id]??={}}}});
vm.runInContext(src,ctx);
const esc=x=>x.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
let total=0;
for(const [mode,entries] of [['strict',paired.filter(x=>x.strict)],['all',paired],['dev',dev]]){
 ui.pool.value=mode;ui.pool.onchange();
 assert.equal(ui.person.innerHTML.split('<option>').length-1,entries.length);
 ui.prev.onclick();assert.equal(ui.person.selectedIndex,entries.length-1);
 ui.next.onclick();assert.equal(ui.person.selectedIndex,0);
 for(const row of entries){
  const text=ui.content.innerHTML.replace(/<[^>]*>/g,'');
  for(const arm of ['uniform','fixed','mixed']){
   const a=row[arm];
   const records=mode==='dev'?[a]:[a.original.near,a.original.far,a.mirror.near,a.mirror.far];
   for(const r of records){assert.ok(text.includes(esc(r.text)));total++}
  }
  ui.next.onclick();
 }
}
assert.equal(total,(12+26)*12+140*3);console.log(total,'displayed text cells verified');
