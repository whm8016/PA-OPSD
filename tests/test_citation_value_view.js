const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const page=fs.readFileSync(process.argv[2],'utf8');
assert(!page.match(/<script [^>]*src=|<iframe|<link rel/i));
const src=page.split('<script>')[1].split('</script>')[0];
let controls={};const ctx={document:{getElementById(i){return controls[i]??={value:i=='filter'?'all':'0'}}}};
vm.createContext(ctx);vm.runInContext(src,ctx);
let counts={};
for(const [name,count] of Object.entries({all:140,abs:22,real:4,pair:6,novel:124,sw:null,both:null})){
 controls.filter.value=name;controls.filter.onchange();
 let n=vm.runInContext('selected.length',ctx);counts[name]=n;if(count)assert.equal(n,count);
 for(let i=0;i<n;i++){
  assert.equal(controls.person.value,String(i));
  const html=controls.body.innerHTML;
  assert.equal(html.split('class=tag>').length,9);
  assert(html.includes('原题 [')&&!html.includes('undefined')&&!html.includes('NaN'));
  controls.next.onclick()
 }
 if(n){controls.prev.onclick();assert.equal(controls.person.value,String(n-1))}
}
console.log(JSON.stringify(counts))
