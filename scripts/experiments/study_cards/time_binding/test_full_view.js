const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const code=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0];
const raw=fs.readFileSync(process.argv[3],'utf8').trim().split('\n').map(JSON.parse);
const el={filter:{selectedIndex:0}};
vm.runInNewContext(code,{document:{getElementById(id){return el[id]??={}}}});
let n=0;
for(let i=0;i<el.filter.innerHTML.split('<option>').length-1;i++){
 el.filter.selectedIndex=i;el.filter.onchange();
 const count=el.person.innerHTML.split('<option>').length-1;
 if(i===0)assert.equal(count,140);
 el.prev.onclick();assert.equal(el.person.selectedIndex,count-1);el.next.onclick();
 for(let j=0;j<count;j++){
  const t=el.content.innerHTML,row=raw[Number(t.match(/第 (\d+) 人/)[1])-1];
  assert.equal(t.split('<article>').length,4);
  const texts=t.split('<article>').slice(1).map(x=>x.split('<pre>')[1].split('</pre>')[0].replaceAll(/<\/?mark>/g,'').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&amp;','&'));
  assert.deepEqual(texts,['uniform','fixed','mixed'].map(k=>row[k].text||'空输出'));
  n+=3;el.next.onclick();
 }
}
console.log(n,'answers verified including all filters');
